"""Separate incomplete fifth year, with a common 30 November cutoff."""

import argparse
import csv
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from acquire import NG, task
from daily import OUT, dump, sha, timeidx
from products import FIRST, PACK, ngl_one, properties, xyz
from spec import Case
from state import source

LOG = NG / "snapshot2026.csv"
TARGETS = {"original": "sealed", "additional": "transfer"}
ROLES = ("references", "sealed", "transfer")
END = timeidx("2026-12-01")
CUT = timeidx("2026-01-01")
ORIG = np.arange(CUT, END - 90)
METHODS = (
    "split",
    "season",
    "persistence",
    "fast_only",
    "slow_only",
    "linear",
    "prior_year",
    "ridge",
    "ridge_daily",
    "aligned",
    "innovation",
    "aligned_fast",
    "harmonic",
    "anomaly",
    "daily",
    "radial",
    "gru",
    "regional",
)


def recorded():
    if not LOG.exists():
        return {}
    with LOG.open(encoding="utf8") as stream:
        return {(s["role"], s["site"]): s for s in csv.DictReader(stream)}


def acquire():
    NG.mkdir(exist_ok=True, parents=True)
    rows = recorded()
    group = []
    for tag in ROLES:
        r = tag + "26"
        (NG / r).mkdir(exist_ok=True)
        jobs = []
        for k in properties(tag).station:
            if (r, k) in rows and rows[r, k]["status"] in ("200", "404"):
                if rows[r, k]["status"] == "200":
                    assert sha(NG / r / f"{k}.2026.trop.zip") == rows[r, k]["sha256"]
                continue
            jobs.append((r, k, 2026))
        random.Random(20261225).shuffle(jobs)
        group.extend(jobs)
    print("pending", len(group), flush=True)
    first = not LOG.exists()
    t = time.monotonic()
    with LOG.open("a", newline="", encoding="utf8") as stream:
        w = csv.writer(stream)
        if first:
            w.writerow(["role", "site", "year", "status", "bytes", "sha256", "utc"])
        for i, key in enumerate(group, 1):
            row = task(key)
            w.writerow([*row, pd.Timestamp.now(tz="UTC").isoformat()])
            stream.flush()
            if i % 10 == 0 or i == len(group) or i == 1:
                print(i, round(time.monotonic() - t, 1), row[:4], flush=True)


def file(tag):
    return PACK / (tag + "26.npz")


def prepare(tag):
    if tag not in ROLES:
        raise ValueError(tag)
    if tag != "references":
        from freeze import require_seal

        require_seal()
    dataset = tag + "26"
    ids = properties(tag)
    entries = recorded()
    jobs = []
    for r in ids.itertuples():
        a = entries[dataset, r.station]
        assert a["status"] in ("200", "404") and int(a["year"]) == 2026
        p = (
            NG / dataset / (r.station + ".2026.trop.zip")
            if a["status"] == "200"
            else None
        )
        jobs.append(
            (dataset, r.station, 2026, xyz(r.lat, r.lon, r.height), p, a["sha256"])
        )
    with ProcessPoolExecutor(3) as pool:
        records = list(pool.map(ngl_one, jobs, chunksize=4))
    n = END - CUT
    daily = np.column_stack([a[0][:n] for a in records])
    hours = np.column_stack([a[1][:n] for a in records])
    info = pd.DataFrame([a[2] for a in records])
    assert np.array_equal(ids.station, info.station)
    assert np.array_equal(np.isfinite(daily), hours >= 18)
    info["through_november"] = np.isfinite(daily).sum(0)
    info.to_csv(PACK / (dataset + "_input.csv"), index=False)
    extra = {}
    if tag == "references":
        extra["recent"] = np.stack([a[3][:n] for a in records], axis=1)
    np.savez(
        file(tag),
        z=daily,
        count=hours,
        names=ids.station.to_numpy(dtype=str),
        start=CUT,
        **extra,
    )
    print(
        tag,
        len(info),
        info.archive.sum(),
        int(info.through_november.sum()),
        "invalid formats",
        info.bad_format.sum(),
        flush=True,
    )


def forecasts():
    from forecast import Model, metadata, model_version, setup
    import torch

    torch.set_num_threads(3)
    m = Model()
    r, z, h = source("ngl", FIRST, 2025)
    assert len(z) == CUT
    with np.load(file("references")) as d:
        assert np.array_equal(d["names"], r.station)
        n = len(ORIG)
        z = np.concatenate([z, d["z"][:n]])
        h = np.concatenate([h, d["recent"][:n]])
    assert len(z) == ORIG[-1] + 1
    forecasts = []
    for tag in TARGETS:
        case = Case(tag, 2026)
        q = case.query()
        f = setup(z, h, r, q, ORIG)
        case.path.mkdir(exist_ok=True, parents=True)
        paths = {"meta": case.path / "meta.npz"}
        np.savez(paths["meta"], **metadata(f, r, q))
        for name, v in m.results(f, z, h, r, q, METHODS, 2022):
            assert np.isfinite(v).all() and v.min() >= 0
            paths[name] = case.path / (name + ".npy")
            np.save(paths[name], np.ascontiguousarray(v, dtype="f4"))
        assert set(paths) == set(METHODS) | {"meta"}
        files = [dict(name=p.name, sha256=sha(p)) for p in paths.values()]
        info = dict(
            case=tag,
            product="ngl",
            year=2026,
            layout=FIRST,
            cut=CUT,
            first=int(ORIG[0]),
            last=int(ORIG[-1]),
            refs=len(f["refs"]),
            min_active=int(f["ref_count"].min()),
            median_active=float(np.median(f["ref_count"])),
            shape=[len(ORIG), len(q), 90],
            variants=list(METHODS),
            files=files,
            source=model_version(),
            mask={},
        )
        dump(info, case.path / "manifest.json")
        forecasts.append(info)
        print(tag, len(q), len(ORIG), flush=True)
    dump(dict(issued=forecasts), OUT / "snapshot2026.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "jobs", nargs="+", choices=["download", "prepare", "predict", "verify"]
    )
    for j in ap.parse_args().jobs:
        if j == "download":
            acquire()
        elif j == "prepare":
            prepare("references")
        elif j == "predict":
            forecasts()
        else:
            for tag in TARGETS.values():
                prepare(tag)
