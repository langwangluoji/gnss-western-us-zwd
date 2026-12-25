"""Produce immutable, complete trajectories and replay them without any later rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd

from center_frame import (
    U,
    F,
    X,
    REGIONS,
    PERIOD,
    STORE,
    SEALED,
    read,
    write,
    table,
    digest,
    load,
    origins,
    query,
    unseen,
)
from center_engine import net, Engine, transform, alternatives, fingerprint
from center_fit import parameters, DECISION
from center_memory import compare
from casework import prepare, Frame
from compare import prediction
from learn_data import local
from stable_issue import material as earlier
from networks import integrity, checksum

METHODS = (
    "S",
    "H",
    "L",
    "mean_L",
    "offset_L",
    "center_L",
    "G",
    "mean_G",
    "offset_G",
    "center_G",
    "blend_L",
    "blend",
    "persistence",
    "split",
)
DIR = STORE / "forecasts"
LIST = U / "forecast_files.csv"
PREFIX = U / "cutoffs.csv"
OLD = U / "earlier.csv"


@lru_cache(1)
def engine():
    return Engine("cpu")


@lru_cache(1)
def source():
    doc = fingerprint()
    for k in (
        "inference.json",
        "center_issue.py",
        "center_fit.py",
        "center_folds.py",
        "coefficients.json",
    ):
        doc[k] = digest(U / k)
    return doc


def validate(p, y, r):
    assert set(p) == set(METHODS)
    n = len(origins(y))
    for k, v in p.items():
        assert v.shape == (n, len(query(r)), 90)
        assert np.isfinite(v).all() and v.min() >= 0.0 and v.max() < 1300
    assert not np.any(np.ptp(p["persistence"], -1))
    for k in ("S", "H"):
        assert np.array_equal(p[k][:-1, :, 1:], p[k][1:, :, :-1])
    for k in ("L", "mean_L", "center_L", "offset_L", "blend_L"):
        assert np.array_equal(p[k][:, :, 7:], p["S"][:, :, 7:])
    if parameters()[y][1] == 0.0:
        assert np.array_equal(p["blend"][:, :, 7:30], p["S"][:, :, 7:30])


def prepare_current(entry):
    z, h, r, q, o, c = entry
    f = prepare(entry)
    g = local(f, z, h, r, q)
    assert len(z) == o[-1] + 1 and not set(["y", "labels"]) & set(f)
    return f, engine().apply(f, g)


def common(f, current):
    m = np.lib.stride_tricks.sliding_window_view(f["mu"][1:], 90, axis=0)
    s = np.lib.stride_tricks.sliding_window_view(f["scale"][1:], 90, axis=0)
    g = np.maximum(0.0, m + s * current["G"])
    l = np.maximum(0.0, m[..., :7] + s[..., :7] * current["L"])
    return dict(
        split=engine().previous.core(f),
        persistence=prediction(f, method="persist"),
        G=g,
        L=l,
        S=np.lib.stride_tricks.sliding_window_view(f["season"][1:], 90, axis=0),
    )


def previous(job):
    r, y = job
    q = net(r, y, mode="old")
    f, cur = prepare_current(q)
    values = common(f, cur)
    if y < 2026:
        c = Frame(r, "target", y)
        ks = dict(
            S="season",
            L="near_location",
            G="gru",
            split="split",
            persistence="persistence",
        )
        x = {k: c.read(v) for k, v in ks.items()}
        check = (
            integrity().set_index(["study", "region", "year"]).loc[("transfer", r, y)]
        )
        for k, v in ks.items():
            if k != "L":
                assert checksum(x[k]) == check[v]
        assert checksum(x["L"]) == checksum(c.read("project_early")[..., :7])
    else:
        d, h = earlier(r)
        x = {k: d[k] for k in ("S", "split", "persistence")}
        x["L"] = d["short_S"][..., :7]
        x["G"] = d["gru"]
    rows = []
    for k, v in values.items():
        assert v.shape == x[k].shape
        diff = np.abs(v - x[k])
        assert diff.max() < 0.005, (r, y, k, diff.max())
        rows.append(
            dict(
                region=r,
                year=y,
                model=k,
                values=int(v.size),
                max_mm=float(diff.max()),
                mean_mm=float(diff.mean()),
                old_values=checksum(x[k]),
            )
        )
    return rows


def evaluate(f, cur, m, y):
    variants = transform(f, cur, m)
    p = alternatives(variants, parameters()[y])
    p["split"] = engine().previous.core(f)
    p["persistence"] = prediction(f, method="persist")
    assert set(p) == set(METHODS)
    return {k: np.ascontiguousarray(p[k], dtype="f4") for k in METHODS}, variants


def folder(r, y):
    return DIR / (r + "_" + str(y))


def files(r, y):
    p = folder(r, y)
    return {k: p / (k + ".npy") for k in METHODS}


def material(r, y):
    d = folder(r, y)
    m = load(d / "record.json")
    assert m["code"] == source() and m["region"] == r and m["year"] == y
    for k, v in m["contents"].items():
        assert digest(d / k) == v, k
    v = {k: np.load(p, mmap_mode="r") for k, p in files(r, y).items()}
    with np.load(d / "metadata.npz") as a:
        t = dict(a)
    assert np.array_equal(t["names"], query(r).station)
    assert np.array_equal(t["origins"], origins(y))
    assert not set(t["planned"]) & set(t["names"]) and set(t["refs"]) <= set(
        t["planned"]
    )
    return v, t, m


def generate(job):
    r, y = job
    p = folder(r, y)
    if not (p / "record.json").exists():
        unseen()
        assert not SEALED.exists()
        p.mkdir(parents=True, exist_ok=True)
        u = net(r, y)
        z, h, ref, q, o, cut = u
        estimates, a, ids = engine().average(z[:cut], h[:cut], ref, q, cut, o)
        f, cur = prepare_current(u)
        assert np.array_equal(ids, f["refs"])
        forecasts, raw = evaluate(f, cur, estimates, y)
        validate(forecasts, y, r)
        items = files(r, y)
        for name, k in items.items():
            np.save(k, forecasts[name])
        meta = p / "metadata.npz"
        np.savez(
            meta,
            names=q.station.to_numpy("U4"),
            planned=ref.station.to_numpy("U4"),
            refs=np.asarray(ids, dtype="U4"),
            origins=o,
        )
        m = dict(
            region=r,
            year=y,
            history=a,
            code=source(),
            clipping={k: int((v < 0).sum()) for k, v in raw.items()},
            contents={f.name: digest(f) for f in [meta, *items.values()]},
        )
        write(p / "record.json", m)
    return inspect(job)


def inspect(job):
    r, y = job
    d, t, m = material(r, y)
    validate(d, y, r)
    hashes = {**m["contents"], "record.json": digest(folder(r, y) / "record.json")}
    return [
        dict(
            region=r,
            year=y,
            name=k,
            n_ref=len(t["refs"]),
            targets=len(t["names"]),
            origins=len(t["origins"]),
            zero=m["history"]["zero_error"],
            day_support=m["history"]["min_dates"],
            bytes=(folder(r, y) / k).stat().st_size,
            sha256=hashes[k],
        )
        for k in sorted(hashes)
    ]


def replay(job):
    r, y = job
    full, meta, doc = material(r, y)
    tests = [0, 59, 126, 190, len(origins(y)) - 1]
    first = net(r, y, idx=0)
    z, h, ref, q, o, cut = first
    assert len(z) == cut + 1
    m, a, ids = engine().average(z[:cut], h[:cut], ref, q, cut, origins(y)[tests])
    np.testing.assert_array_equal(ids, meta["refs"])
    rows = []
    for j, idx in enumerate(tests):
        entry = net(r, y, idx=idx)
        assert entry[0].shape[0] == entry[1].shape[0] == cut + idx + 1
        check = compare(entry)
        f, cur = prepare_current(entry)
        p, _ = evaluate(f, cur, {k: v[j : j + 1] for k, v in m.items()}, y)
        for tag in METHODS:
            diff = np.abs(p[tag][0] - full[tag][idx])
            assert diff.max() < 0.005, (r, y, idx, tag, diff.max())
            rows.append(
                dict(
                    region=r,
                    year=y,
                    issue=idx,
                    model=tag,
                    values=int(diff.size),
                    max_mm=float(diff.max()),
                    mean_mm=float(diff.mean()),
                    features=max(check.values()),
                )
            )
    return rows


def main(step, workers):
    if step != "verify":
        unseen()
        assert not SEALED.exists()
    jobs = [(r, y) for y in PERIOD for r in REGIONS]
    work, out = {
        "earlier": (previous, OLD),
        "issue": (generate, LIST),
        "audit": (replay, PREFIX),
        "verify": (inspect, LIST),
    }[step]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(work, jobs):
            print(step, block[0]["region"], block[0]["year"], len(block), flush=True)
            rows.extend(block)
    d = pd.DataFrame(rows)
    print(out.name, len(d), table(out, d))
    if "max_mm" in d:
        print(d["values"].sum(), d.max_mm.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["earlier", "issue", "audit", "verify"])
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    a = parser.parse_args()
    main(a.step, a.workers)
