"""Annual training and predictor histories. No evaluation observation reader."""

import argparse
import calendar
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from stable_design import (
    REGIONS,
    STORE,
    YEAR,
    F,
    X,
    digest,
    frame,
    load,
    read,
    references,
    table,
    timeidx,
    write,
)
from annual_surface import build
from casework import Frame, prepare
from choose_calendar import read as choice
from make_issues import code, configure, local_models, near
from observations import verified_reference
from reference_update import combine, signals

HIST = STORE / "histories"
YEARS = tuple(range(2017, YEAR))
MODES = ("train", "query")
ARCHIVE = F / "historical.csv"


def year_size(y):
    return 365 + int(calendar.isleap(y))


def fold_ids(reg, r):
    tags = read(X / ("folds_" + reg + ".csv")).set_index("station")
    assert r.station.is_unique and set(r.station) == set(tags.index)
    g = tags.loc[r.station, "fold"].to_numpy()
    assert set(g) == {0, 1, 2, 3}
    for k in range(4):
        assert set(r.physical_group[g == k]).isdisjoint(r.physical_group[g != k])
    return g


@lru_cache(1)
def engines():
    configure(42)
    return local_models("cpu"), choice()["calendar"]


def compute(net):
    z, h, r, q, o, cut = net
    assert cut <= o[0] and len(z) == len(h) == o[-1] + 1
    assert set(r.station).isdisjoint(q.station)
    models, w = engines()
    f = prepare(net)
    s = build(z[:cut], r, q, o, cut, f)
    early = near(net, f, models, "cpu")
    assert early.shape == (len(o), len(q), 7)
    return dict(
        S=f["season"],
        T=f["twelve"],
        M=combine(s, w),
        sd=f["scale"],
        early=early,
        weather=signals(z, s, q)["adaptive"],
    )


@lru_cache(1)
def version():
    d = code()
    for name in ("crossfit.py", "stable_design.py", "estimation.json", "protocol.json"):
        d["new_" + name] = digest(F / name)
    for reg in REGIONS:
        d["folds_" + reg] = digest(X / ("folds_" + reg + ".csv"))
        for phase in ("history", "stream"):
            d[reg + "_" + phase] = digest(verified_reference(reg, phase))
    return d


def pocket(reg, y, mode):
    assert reg in REGIONS and y in YEARS and mode in MODES
    return HIST / f"{reg}_{y}_{mode}.npz"


def make(reg, y, mode):
    n = year_size(y)
    cut = timeidx(f"{y}-01-01")
    o = np.arange(cut, cut + n - 90)
    r, z, h = references(reg, f"{y+1}-01-01")
    assert len(z) == cut + n and len(h) == len(z)
    result = {}
    error = {}
    if mode == "train":
        g = fold_ids(reg, r)
        for k in range(4):
            i = g != k
            j = ~i
            ref = r[i].reset_index(drop=True)
            q = r[j].reset_index(drop=True)
            assert set(ref.physical_group).isdisjoint(q.physical_group)
            u = compute((z[: o[-1] + 1, i], h[: o[-1] + 1, i], ref, q, o, cut))
            for name, v in u.items():
                if name not in result:
                    shape = list(v.shape)
                    shape[1] = len(r)
                    result[name] = np.full(shape, np.nan, dtype=v.dtype)
                result[name][:, j] = v
        assert all(np.isfinite(v).all() for v in result.values())
        result.update(stations=r.station.to_numpy("U4"), obs=z[cut:], fold=g)
        assert set(r.station).isdisjoint(frame(reg, "target").station)
    else:
        assert mode == "query"
        q = frame(reg, "target")
        result = compute((z[: o[-1] + 1], h[: o[-1] + 1], r, q, o, cut))
        prev = Frame(reg, "target", y)
        assert np.array_equal(prev.info()["names"], q.station)
        for name, k in (("S", "season"), ("T", "twelve"), ("early", "near_location")):
            a = prev.matrix(k)
            b = result[name]
            assert b.shape == a.shape
            error[k] = float(np.max(np.abs(b - a)))
            assert error[k] < 0.005, (reg, y, k, error[k])
        result.update(stations=q.station.to_numpy("U4"))
    return result, error


def record(job):
    reg, y, mode = job
    path = pocket(*job)
    end = path.with_suffix(".json")
    if end.exists():
        meta = load(end)
        assert meta["code"] == version() and meta["summary"]["sha256"] == digest(path)
    else:
        a, error = make(reg, y, mode)
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, **a)
        tmp.replace(path)
        summary = dict(
            region=reg,
            year=y,
            mode=mode,
            rows=a["S"].shape[0],
            sites=len(a["stations"]),
            labels=int(np.isfinite(a["obs"]).sum()) if mode == "train" else 0,
            max_mm=max(error.values(), default=0.0),
            sha256=digest(path),
        )
        meta = dict(summary=summary, numerical=error, code=version())
        write(end, meta)
    return meta["summary"]


def data(reg, y, mode):
    p = pocket(reg, y, mode)
    meta = load(p.with_suffix(".json"))
    assert meta["code"] == version() and meta["summary"]["sha256"] == digest(p)
    with np.load(p) as f:
        d = dict(f)
    assert ("obs" in d) == (mode == "train")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    ap.add_argument("--regions", nargs="+", default=REGIONS, choices=REGIONS)
    ap.add_argument("--years", nargs="+", default=YEARS, choices=YEARS, type=int)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    args = ap.parse_args()
    HIST.mkdir(parents=True, exist_ok=True)
    jobs = [
        (reg, y, mode)
        for reg in args.regions
        for y in args.years
        for mode in args.modes
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        out = []
        for v in pool.map(record, jobs):
            print(v["region"], v["year"], v["mode"], v["max_mm"], flush=True)
            out.append(v)
    if len(jobs) == len(REGIONS) * len(YEARS) * len(MODES):
        d = pd.DataFrame(out).sort_values(["mode", "region", "year"])
        assert not d.duplicated(["mode", "region", "year"]).any()
        assert d.query("mode=='query'").labels.sum() == 0
        # JSON sorts keys on disk. Keep the CSV order independent of cache hits.
        fields = "region year mode rows sites labels max_mm sha256".split()
        print("bound", table(ARCHIVE, d[fields]))


if __name__ == "__main__":
    main()
