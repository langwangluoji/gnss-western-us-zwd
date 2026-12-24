"""Reconstruct first-week model departures using reference archives alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
C = HERE.parent / "20261225_calendar90"
J = HERE.parent / "20261225_pacific90"
sys.path[:0] = [str(J), str(C)]
from pacific_frame import REGIONS, NEW
from pacific_inputs import regional, stations
from archive_design import RAW, DOMAINS, sha, dump
from calibration_folds import assignments
from calendar_inputs import references, geometry
from choose_calendar import read
from annual_surface import build
from reference_update import combine
from make_issues import local_models, near, code
from casework import prepare
from fit_responses import configure
from daily import timeidx
from season import fit_cycle

GROUPS = {"calendar": DOMAINS, "pacific": REGIONS}
HIST = RAW / "first_week"
START = 2013
PLAN = HERE / "projection_plan.json"


def settings(region):
    assert region in DOMAINS + REGIONS
    return ("calendar", 2026) if region in DOMAINS else ("pacific", 2025)


def folds(region, labels):
    ordered = {g: i for i, g in enumerate(dict.fromkeys(labels))}
    n = len(ordered)
    if region in DOMAINS:
        a = assignments(region)
        assert len(a) == n == len(labels)
        return a
    x = np.random.default_rng(202612253 + REGIONS.index(region)).permutation(
        np.arange(n) % 4
    )
    a = np.array([x[ordered[g]] for g in labels])
    assert all(len(set(a[np.asarray(labels) == v])) == 1 for v in ordered)
    return a


def source(reg, end):
    if reg in DOMAINS:
        r, z, h = references(reg, end)
        q = geometry(reg, "target")
    else:
        r, z, h = regional(reg, end)
        q = stations(reg, "target")
    assert set(r.station).isdisjoint(q.station) and len(z) == len(h) == end
    return r, z, h, q


def directory(reg, y):
    return HIST / "grouped" / f"{reg}_{y}.npz"


def identity(reg):
    tag, _ = settings(reg)
    d = code()
    for f in [
        PLAN,
        HERE / "fold_note.json",
        HERE / "projection_history.py",
        C / "calibration_folds.py",
        C / "assignments.csv",
        C / "reference_update.py",
    ]:
        d[f.name] = sha(f)
    if tag == "pacific":
        for f in ["pacific_inputs.py", "pacific_frame.py", "sites.csv", "static.csv"]:
            d["pacific_" + f] = sha(J / f)
        if reg in NEW:
            d["pacific_references"] = sha(J / "reference_inputs.json")
        else:
            p = HERE.parent / "20261225_transfer90"
            for f in ["history_inputs.json", "stream_inputs.json", "observations.py"]:
                d[f] = sha(p / f)
    return d


@lru_cache(None)
def learn():
    configure(42)
    return local_models("cpu"), read()["calendar"]


def historical(z, h, r, q, o):
    assert len(z) == len(h) == o[-1] + 1
    models, beta = learn()
    net = z, h, r, q, o, int(o[0])
    f = prepare(net)
    s = build(z[: o[0]], r, q, o, int(o[0]), f)
    c = combine(s, beta)
    p = near(net, f, models, "cpu")
    a = p.astype(float).mean(-1) - np.mean(
        [c[j : j + len(o)] for j in range(1, 8)], axis=0, dtype=float
    )
    assert a.shape == (len(o), len(q)) and np.isfinite(a).all()
    return a, c[: len(o)]


def read_history(reg, y, source_id=None):
    p = directory(reg, y)
    d = json.loads(p.with_suffix(".json").read_bytes())
    assert (
        d["region"] == reg
        and d["year"] == y
        and d["sources"] == (identity(reg) if source_id is None else source_id)
    )
    assert d["last"] == timeidx(f"{y + 1}-01-01") - 1
    if d["skip"]:
        assert d["min_history"] < 10 and not p.exists()
        return d, None
    assert sha(p) == d["sha256"]
    with np.load(p) as f:
        return d, dict(f)


def record(job):
    reg, y = job
    _, limit = settings(reg)
    assert START <= y < limit
    p = directory(reg, y)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = p.with_suffix(".json")
    src = identity(reg)
    if meta.exists():
        d, _ = read_history(reg, y, src)
        return d
    first = timeidx(f"{y}-01-01")
    end = timeidx(f"{y + 1}-01-01")
    r, z, h, q = source(reg, end)
    years = folds(reg, r.physical_group.values)
    good, _, _ = fit_cycle(z[:first], 4)
    counts = [int((good & (years != k)).sum()) for k in range(4)]
    d = dict(
        region=reg,
        year=y,
        last=end - 1,
        min_history=min(counts),
        skip=min(counts) < 10,
        sources=src,
    )
    if d["skip"]:
        dump(d, meta)
        return d
    o = np.arange(first, end)
    a = np.full((len(o), len(r)), np.nan)
    c = a.copy()
    for k in range(4):
        pick = years == k
        a[:, pick], c[:, pick] = historical(
            z[:, ~pick],
            h[:, ~pick],
            r[~pick].reset_index(drop=True),
            r[pick].reset_index(drop=True),
            o,
        )
    assert np.isfinite(a).all() and np.isfinite(c).all()
    result, _ = historical(z, h, r, q, o)
    tmp = p.with_suffix(".new.npz")
    np.savez(
        tmp,
        days=o,
        query=result,
        pseudo=a,
        reference_calendar=c,
        reference_obs=z[first:],
        names=q.station.values.astype(str),
        ref=r.station.values.astype(str),
        fold=years,
    )
    os.replace(tmp, p)
    d.update(
        sha256=sha(p),
        reference=len(r),
        query=len(q),
        days=len(o),
        rms=float(np.sqrt(np.mean(result**2))),
    )
    dump(d, meta)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--regions", nargs="+")
    ap.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    ap.add_argument("--years", type=int, nargs="+")
    args = ap.parse_args()
    regs = args.regions or GROUPS[args.group]
    assert set(regs) <= set(GROUPS[args.group])
    jobs = [(r, y) for r in regs for y in (args.years or range(START, settings(r)[1]))]
    with ProcessPoolExecutor(args.workers) as pool:
        for d in pool.map(record, jobs):
            print(
                d["region"],
                d["year"],
                d["min_history"],
                d.get("rms", "skipped"),
                flush=True,
            )


if __name__ == "__main__":
    main()
