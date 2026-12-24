"""Reference stations as rotating pseudo-queries in strict annual hindcasts."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from archive_design import DOMAINS, HERE, RAW, REFS, SEED, dump, sha
from calendar_inputs import CUT, annual_stop, geometry, hours_end, references
from annual_surface import build
from reference_update import signals

HISTORY = tuple(range(2012, 2017))
FOLDS = 4
HOME = RAW / "cross_fit"


def assignments(reg):
    assert reg in DOMAINS
    a = np.arange(REFS, dtype=np.int16) % FOLDS
    return np.random.default_rng(SEED + 100 + DOMAINS.index(reg)).permutation(a)


def frame(reg, y, k):
    assert y in HISTORY and annual_stop(y) <= CUT
    full, data, hours = references(reg, annual_stop(y))
    o = hours_end(y)
    belongs = assignments(reg) == k
    assert len(full) == len(belongs) and belongs.sum() == REFS // FOLDS
    assert full.station.is_unique and full.station.is_monotonic_increasing
    r = full[~belongs].reset_index(drop=True)
    q = full[belongs].reset_index(drop=True)
    m = o[-1] + 1
    assert m + 90 == len(data)
    net = (data[:m, ~belongs], hours[:m, ~belongs], r, q, o, int(o[0]))
    labels = data[o[0] :, belongs]
    return net, labels


def fingerprint(reg):
    names = [
        "development.json",
        "static.csv",
        "calendar_inputs.py",
        "archive_design.py",
        "annual_surface.py",
        "reference_update.py",
        "calibration_folds.py",
        "before_inputs.json",
    ]
    return dict(
        sources={p: sha(HERE / p) for p in names},
        region=reg,
        assignment=assignments(reg).tolist(),
    )


def path(reg, y):
    return HOME / f"{reg}_{y}.npz"


def checked(reg, y):
    p = path(reg, y)
    doc = json.loads(p.with_suffix(".json").read_bytes())
    assert doc["identity"] == fingerprint(reg) and doc["sha256"] == sha(p)
    return doc


def fit_frame(job):
    reg, y = job
    assert reg in DOMAINS and y in HISTORY
    p = path(reg, y)
    if p.with_suffix(".json").exists():
        return checked(reg, y)["folds"]
    records = []
    parts = []
    for k in range(FOLDS):
        (z, h, r, q, o, cut), labels = frame(reg, y, k)
        assert not set(r.station) & set(q.station) and cut == o[0]
        s = build(z[:cut], r, q, o, cut)
        x = signals(z, s, q)
        d = dict(
            table=s.stack(),
            sd=s.scale,
            names=q.station.values.astype(str),
            labels=labels,
            **x,
        )
        parts.append(d)
        n = np.isfinite(labels).sum(axis=0)
        records.append(
            dict(
                region=reg,
                year=y,
                fold=k,
                refs=len(s.ref),
                queries=len(q),
                enough=int((n >= 180).sum()),
                days=int(n.sum()),
                start=int(o[0]),
                last=int(o[-1]),
            )
        )
    joined = {
        k: np.concatenate([d[k] for d in parts], axis=(0 if k == "names" else 1))
        for k in parts[0]
    }
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **joined)
    os.replace(tmp, p)
    dump(
        dict(identity=fingerprint(reg), sha256=sha(p), folds=records),
        p.with_suffix(".json"),
    )
    return records


def development(workers):
    HOME.mkdir(exist_ok=True, parents=True)
    jobs = [(r, y) for r in DOMAINS for y in HISTORY]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for v in pool.map(fit_frame, jobs):
            print(
                v[0]["region"],
                v[0]["year"],
                [d["refs"] for d in v],
                sum(k["enough"] for k in v),
                flush=True,
            )
            rows.extend(v)
    pd.DataFrame(rows).to_csv(
        HERE / "spatial_folds.csv", index=False, lineterminator="\n"
    )
    stations = []
    receipts = {}
    for reg in DOMAINS:
        f = geometry(reg, "reference")
        for name, k in zip(f.station, assignments(reg)):
            stations.append(dict(station=name, region=reg, fold=k))
        for y in HISTORY:
            receipts[path(reg, y).name] = checked(reg, y)["sha256"]
    pd.DataFrame(stations).to_csv(
        HERE / "assignments.csv", index=False, lineterminator="\n"
    )
    dump(receipts, HERE / "development_arrays.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    development(p.parse_args().workers)
