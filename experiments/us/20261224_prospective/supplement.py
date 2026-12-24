"""Prospective secondary forecast following the measured reporting delay."""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from snapshot import (
    HERE,
    ROOT,
    ORIGIN,
    CUT,
    GROUPS,
    RESULT,
    MANIFEST,
    FIRST_VALID,
    LAST_VALID,
    dates,
    network,
    info,
    stamp,
)
from daily import dump, sha
from state import state
from separation import climatology
from probability import NAMES, intervals
from spec import BANDS, PRIMARY

TRANSFER = Path(__file__).resolve().parent.parent / "20261225_transfer90"
sys.path.insert(0, str(TRANSFER))
from temporal_law import load
from age_effect import laws
from freeze import require_seal

DEST = ROOT / "age_adjusted"
FILE = HERE / "age_issue.json"
PERIODS = ("D1-7", *PRIMARY)
KEYS = ["panel", "station", "lat", "lon", "height_m"]
LIMIT = dt.datetime.fromisoformat(FIRST_VALID + "T00:00:00+00:00")


def originals():
    require_seal()
    m = info(MANIFEST)
    assert m["prospective"] == [FIRST_VALID, LAST_VALID]
    assert info(HERE / "reference.json")["nominal_gap"] == 12
    for k, v in m["files"].items():
        assert sha(RESULT / k) == v["sha256"]
    return pd.read_csv(RESULT / "prospective_daily.csv")


def version():
    inputs = [
        HERE / k
        for k in [
            "supplement.py",
            "supplement.json",
            "snapshot.py",
            "reference.json",
            "issue.json",
            "delay_plan.json",
            "delay_years.csv",
            "delay_summary.csv",
        ]
    ]
    inputs.extend(
        TRANSFER / k
        for k in [
            "rank_law_fit.json",
            "temporal_law.py",
            "age_plan.json",
            "age_effect.py",
        ]
    )
    return {p.name: sha(p) for p in inputs}


def table(grid, daily):
    stamps = dates(ORIGIN)
    total = []
    for panel in GROUPS:
        z, h, r, q = network(panel, ORIGIN)
        f = state(z, h, r, q, np.array([ORIGIN]), CUT)
        season = climatology(f, z[:CUT], r, q)["season"][1:].T
        scale = f["scale"][1:].T
        assert season.shape == scale.shape == (len(q), 90)
        base = daily.query("panel==@panel")
        sites = (
            base.loc[base.lead == 1, KEYS]
            .set_index("station")
            .loc[q.station]
            .reset_index()
        )
        obs = (
            base.pivot(index="station", columns="lead", values="season")
            .loc[sites.station]
            .to_numpy()
        )
        np.testing.assert_allclose(obs, season, rtol=0, atol=0.0002)
        bands = [(f"D{j}", j, j) for j in range(1, 91)]
        bands.extend((k, *BANDS[k]) for k in PERIODS if k not in ("D30", "D90"))
        rec = []
        for key, lo, hi in bands:
            ix = slice(lo - 1, hi)
            df = sites.copy()
            df["endpoint"] = key
            df["first"] = lo
            df["last"] = hi
            df["from_utc"] = stamps[lo - 1].date().isoformat()
            df["to_utc"] = stamps[hi - 1].date().isoformat()
            mu = obs[:, ix].mean(1)
            s = scale[:, ix].mean(1, dtype="f8")
            df["age_center"] = mu
            df["mean_scale"] = s
            opt = (
                laws(key, 12)
                if key in ("D1", "D30", "D90", *PERIODS)
                else {"age": ("anchor", key), "fresh": ("projection", key)}
            )
            for label in ["age", "fresh"]:
                model, idx = opt[label]
                for level in (50, 90):
                    low, high = intervals(grid[model], idx, mu, s, level)
                    df[f"{label}_lo{level}"] = low
                    df[f"{label}_hi{level}"] = high
            rec.append(df)
        total.append(pd.concat(rec))
    t = pd.concat(total).sort_values(["panel", "station", "first", "last"])
    assert len(t) == 94 * 341 and not t.isna().any().any()
    return t


def issue():
    assert not FILE.exists() and not DEST.exists() and stamp() < LIMIT
    grid, _ = load()
    t = table(grid, originals())
    DEST.mkdir()
    entries = {}
    for tag, tt in (
        ("daily", t.loc[t["first"] == t["last"]]),
        ("windows", t.loc[t.endpoint.isin(PERIODS)]),
    ):
        p = DEST / ("age_" + tag + ".csv")
        tt.to_csv(
            p,
            index=False,
            float_format="%.8f",
            encoding="utf-8-sig",
            lineterminator="\n",
        )
        entries[p.name] = dict(rows=len(tt), sha256=sha(p), bytes=p.stat().st_size)
    mark = stamp()
    assert mark < LIMIT
    doc = dict(
        issued_utc=mark.isoformat(),
        inputs=version(),
        files=entries,
        origin="2026-12-24",
        first=FIRST_VALID,
        last=LAST_VALID,
        gap=12,
        primary=False,
        labels_observed=False,
    )
    dump(doc, FILE)
    print(doc["issued_utc"], entries, flush=True)


def audit():
    daily = originals()
    d = info(FILE)
    assert (
        d["inputs"] == version() and dt.datetime.fromisoformat(d["issued_utc"]) < LIMIT
    )
    grids, _ = load()
    targets = daily.pivot(index=["panel", "station"], columns="lead", values="season")
    for name, details in d["files"].items():
        assert sha(DEST / name) == details["sha256"]
        u = pd.read_csv(DEST / name)
        count = 90 if name == "age_daily.csv" else len(PERIODS)
        assert (
            len(u) == 341 * count
            and not u.duplicated(["panel", "station", "endpoint"]).any()
        )
        assert u.from_utc.min() == FIRST_VALID and u.to_utc.max() == LAST_VALID
        for key, df in u.groupby("endpoint"):
            i = list(NAMES).index(key)
            a, b = NAMES[key]
            assert len(df) == 341 and df["first"].eq(a).all() and df["last"].eq(b).all()
            w = df.set_index(["panel", "station"]).reindex(targets.index)
            mu = targets.loc[:, a:b].mean(axis=1)
            np.testing.assert_allclose(mu, w.age_center, atol=1.0e-8, rtol=0.0)
            for tag, model in [("age", "anchor"), ("fresh", "projection")]:
                for lvl in [50, 90]:
                    for part, ix in (("lo", 99 - lvl), ("hi", 99 + lvl)):
                        q = grids[model]["q"][i, ix]
                        expect = np.maximum(0.0, mu + w.mean_scale * q)
                        np.testing.assert_allclose(
                            expect, w[f"{tag}_{part}{lvl}"], atol=1.0e-6, rtol=0.0
                        )
        print("checked", name, len(u), flush=True)
    for e in ["D1", "D1-7", "D1-30", "D1-90"]:
        df = pd.read_csv(DEST / ("age_daily.csv" if e == "D1" else "age_windows.csv"))
        df = df[(df.endpoint == e) & (df.panel == "original")]
        print(
            e,
            "n",
            len(df),
            "mean width, age and fresh",
            *[(df[f"{k}_hi90"] - df[f"{k}_lo90"]).mean() for k in ["age", "fresh"]],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actions", nargs="+", choices=["issue", "audit"])
    for k in p.parse_args().actions:
        {"issue": issue, "audit": audit}[k]()
