"""Fit reference-only time dependence at every earlier and every new location."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import pandas as pd
from transfer_setup import HERE, ROOT, REGIONS, dump, sha
from casework import frames, network, Frame
from carry import YEARS
from learn_data import entry, data, split
from adaptive_memory import maps
from daily import timeidx

CACHE = ROOT / "empirical"


def source():
    return {
        k: sha(HERE / k)
        for k in ["adaptive_memory.py", "memory_estimate.py", "reliability_plan.json"]
    }


def inputs(reg, yr, tag):
    cut = timeidx(f"{yr}-01-01")
    if yr in YEARS:
        assert tag in range(4)
        ref, z, _ = data(reg)
        keep = split(ref)[tag]
        r = ref[~keep].reset_index(drop=True)
        q = ref[keep].reset_index(drop=True)
        with np.load(entry(reg, yr, tag) / "design.npz") as f:
            np.testing.assert_array_equal(f["names"], q.station.values)
        return z[:cut, ~keep], r, q, cut
    # Only pre-January observations are supplied to the empirical time dependence.
    c = Frame(reg, tag, yr)
    z, h, r, q, o, start = network(c, 0)
    assert start == cut and len(z) == cut + 1
    return z[:cut].copy(), r, q, cut


def path(reg, yr, tag):
    return CACHE / f"{reg}_{yr}_{tag}.npz"


def build(args):
    t = time.monotonic()
    reg, yr, tag = args
    p = path(*args)
    identity = source()
    manifest = p.with_suffix(".json")
    if manifest.exists():
        meta = json.loads(manifest.read_bytes())
        assert meta["code"] == identity and sha(p) == meta["sha256"]
        return meta
    z, r, q, cut = inputs(reg, yr, tag)
    assert len(z) == cut
    v = maps(z, r, q, cut)
    assert all(np.isfinite(x).all() for x in v.values())
    np.savez(p, names=q.station.to_numpy(dtype=str), **v)
    assert source() == identity
    m = dict(
        region=reg,
        year=yr,
        panel=tag,
        n=len(q),
        median_history=float(np.median(v["years"])),
        valid=int((v["years"] >= 3).sum()),
        mean_lag1=float(v["annual"][:, 0].mean()),
        mean_lag7=float(v["annual"][:, 6].mean()),
        mean_shrink=float(v["reliability"].mean()),
        sha256=sha(p),
        code=identity,
    )
    dump(m, manifest)
    print(
        reg,
        yr,
        tag,
        m["valid"],
        round(m["mean_lag1"], 3),
        round(time.monotonic() - t, 2),
        flush=True,
    )
    return m


def read(reg, yr, tag, names):
    p = path(reg, yr, tag)
    info = json.loads(p.with_suffix(".json").read_bytes())
    assert sha(p) == info["sha256"] and source() == info["code"]
    with np.load(p) as d:
        np.testing.assert_array_equal(names, d["names"])
        return dict(d)


def execute(mode, workers):
    CACHE.mkdir(exist_ok=True, parents=True)
    if mode == "development":
        jobs = [(reg, y, j) for reg in REGIONS for y in YEARS for j in range(4)]
    else:
        jobs = [(c.region, c.year, c.name) for c in frames()]
    with ProcessPoolExecutor(max_workers=workers) as exe:
        rows = list(exe.map(build, jobs))
    pd.DataFrame(rows).drop(columns="code").to_csv(
        HERE / ("memory_" + mode + ".csv"), index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["development", "transfer"], nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    arg = parser.parse_args()
    for step in arg.mode:
        execute(step, arg.workers)
