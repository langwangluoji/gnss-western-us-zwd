"""Recount issued trajectories and split the error of year-to-year changes."""

from pathlib import Path
import sys
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
Z = HERE.parent
Y = Z.parent / "20261225_matched_networks"
sys.path[:0] = [str(Y / "anomalies"), str(Y)]
from check_pairs import (
    OUT,
    COHORTS,
    YEARS,
    WORK,
    paths,
    save,
    checksum,
    build,
    integrity,
    verify,
    sha,
    BINDING,
)
from change_terms import make_calendar, derive, levels, changes, HEADS
import importlib.util

_spec = importlib.util.spec_from_file_location("joined_catalog", Z / "catalog.py")
_catalog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_catalog)
write, load, digest = _catalog.write, _catalog.load, _catalog.digest

CACHE = WORK / "calendar_changes"
E = HERE / "evidence"
AUDIT = E / "ledger.json"
SEAL = Y / "binding.json"
PAIRS = OUT / "receipt.json"
RAW = Y / "evidence/annual.csv"


def bindings():
    key = verify()
    assert key == sha(BINDING)
    return {
        str(p.relative_to(Z.parent)).replace("\\", "/"): sha(p)
        for p in (
            BINDING,
            PAIRS,
            SEAL,
            RAW,
            Y / "evidence/receipt.json",
            HERE / "design.json",
            HERE / "change_terms.py",
            HERE / "reconcile.py",
            Y / "anomalies/difference.py",
            Y / "anomalies/check_pairs.py",
            Y / "networks.py",
            Y / "synthesis.py",
        )
    }


def compare_frames(new, prior, on, fields):
    assert len(new) == len(prior)
    joined = new.merge(prior, on=on, validate="one_to_one", suffixes=("", "_old"))
    assert len(joined) == len(prior)
    diffs = {}
    for left, right in fields:
        n = joined[left].values
        o = joined[right + ("_old" if right in new else "")].values
        np.testing.assert_allclose(
            n, o, atol=1e-6, rtol=0, equal_nan=True, err_msg=left
        )
        diffs[left] = float(np.nanmax(abs(n - o)))
    return diffs


def check(g, r, lv, dy):
    original = pd.read_csv(RAW)
    old = original[
        (original.study == g)
        & (original.region == r)
        & (original.model.isin(["season", *HEADS]))
        & original.endpoint.isin(lv.endpoint.unique())
    ]
    new = lv[(lv.support == "standard") & lv.model.isin(["season", *HEADS])]
    ev = compare_frames(
        new,
        old,
        ["endpoint", "model", "year"],
        [
            ("sites", "sites"),
            ("cases", "records"),
            ("rmse", "rmse"),
            ("mse", "mse"),
            ("bias", "bias"),
            ("mae", "mae"),
        ],
    )
    f = OUT / f"pairs_{g}_{r}.csv.gz"
    assert digest(f) == next(
        d["digest"]
        for d in load(PAIRS)["archives"]
        if d["study"] == g and d["region"] == r
    )
    q = pd.read_csv(f)
    ref = q[q.lag.isin([0, 90]) & q.model.eq("short")]
    t = dy[dy.model.eq("short")].copy()
    t["net"] = t["correction_term"] + t["interaction"]
    df = compare_frames(
        t,
        ref,
        ["lag", "a", "b", "support", "endpoint", "model"],
        [
            (n, n)
            for n in [
                "sites",
                "cases",
                "target_sq",
                "season_sq",
                "model_sq",
                "season_rms",
                "model_rms",
            ]
        ]
        + [("net", "gain_sq")],
    )
    return dict(annual=len(new), pairs=len(t), diff_levels=ev, diff_changes=df)


def run(group):
    g, r, sources = group
    assert sources == bindings()
    out = CACHE / f"{g}_{r}"
    f = out / "receipt.json"
    if f.exists():
        rc = load(f)
        assert rc["input"] == sources
        for k, v in rc["hashes"].items():
            assert digest(out / k) == v
        return rc
    rows = integrity().set_index(["study", "region", "year"])
    series = {}
    lv = []
    tr = []
    trace = []
    for y in YEARS:
        spec = rows.loc[g, r, y]
        panel = build(g, r, y)
        assert panel.n == spec.starts and panel.m == spec.sites
        assert sha(panel.case.path / "info.npz") == spec["info"]
        z = paths(panel.case, g)
        assert all(checksum(t) == spec[k] for k, t in z.items())
        if y == 2017:
            initial = make_calendar(z["season"])
            codes = panel.names.copy()
        assert np.array_equal(codes, panel.names)
        pred, clipping = derive(z, initial, y)
        tr.extend(clipping)
        trace.append(
            dict(study=g, region=r, year=y, **{k: checksum(q) for k, q in pred.items()})
        )
        lv.extend(levels(pred, panel.yday, panel.nobs, y))
        series[y] = dict(
            **pred, obs=panel.yday, days=panel.nobs, names=panel.names, year=y
        )
    body = []
    for a, b in combinations(YEARS, 2):
        body.extend(changes(series[a], series[b]))
    absolute = pd.DataFrame(lv).assign(study=g, region=r)
    annual = pd.DataFrame(body).assign(study=g, region=r)
    extra = check(g, r, absolute, annual)
    out.mkdir(exist_ok=True, parents=True)
    d = {
        "absolute.csv.gz": absolute,
        "changes.csv.gz": annual,
        "clipping.csv": pd.DataFrame(tr).assign(study=g, region=r),
        "paths.csv": pd.DataFrame(trace),
    }
    hashes = {k: save(v, out / k) for k, v in d.items()}
    rc = dict(
        input=sources,
        hashes=hashes,
        study=g,
        region=r,
        checks=extra,
        valid_curves=len(initial.T),
        missing_levels=int(absolute.sites.eq(0).sum()),
        missing_changes=int(annual.sites.eq(0).sum()),
    )
    write(f, rc)
    print(
        g,
        r,
        rc["valid_curves"],
        rc["missing_levels"],
        rc["missing_changes"],
        max(extra["diff_levels"].values()),
        max(extra["diff_changes"].values()),
        flush=True,
    )
    return rc


def inputs(check=True):
    sources = bindings()
    allrec = []
    for g, r in COHORTS:
        d = CACHE / f"{g}_{r}"
        info = load(d / "receipt.json")
        assert info["input"] == sources
        if check:
            assert {k: digest(d / k) for k in info["hashes"]} == info["hashes"]
        allrec.append({k: v for k, v in info.items() if k != "input"})
    assert sum(row["valid_curves"] for row in allrec) == 608
    return sources, allrec


def merged(name):
    return pd.concat(
        [
            pd.read_csv(CACHE / f"{g}_{r}" / name, float_precision="round_trip")
            for g, r in COHORTS
        ],
        ignore_index=True,
    )


def publish():
    sources, files = inputs()
    E.mkdir(exist_ok=True, parents=True)
    ledger = {}
    for name in ["absolute.csv.gz", "changes.csv.gz", "paths.csv", "clipping.csv"]:
        v = merged(name)
        ledger[name] = save(v, E / name)
    print(write(AUDIT, dict(sources=sources, verification=files, tables=ledger)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "all", "publish"])
    p.add_argument("--workers", default=3, type=int)
    a = p.parse_args()
    source = bindings()
    if a.action == "check":
        # One full list without exporting any of the new comparisons.
        result = run((*COHORTS[0], source))
        print(result["checks"])
    elif a.action == "all":
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rc = list(pool.map(run, [(g, r, source) for g, r in COHORTS]))
        print(len(rc), "verified")
        publish()
    else:
        publish()
