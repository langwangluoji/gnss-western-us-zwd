"""Replicate the post hoc correction identities using only the public summaries."""

from pathlib import Path
import sys
import json

import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from catalog import Y, table, load, write, digest

E = HERE / "evidence"
LEVELS = ["rmse", "mse", "bias", "mae"]
KEY = ["model", "support", "endpoint"]
GROUPS = ["nine_regions", "pacific"]
YEARS = range(2017, 2026)


def pooled(t, fields, keys):
    """List mean within region, region mean per year or pair, common support."""
    assert not t.duplicated(keys + ["study", "region"]).any()
    by = t.groupby(keys)
    assert by.size().eq(t[["study", "region"]].drop_duplicates().shape[0]).all()
    counts = by[["cases", "sites"]].sum()
    keep = by.sites.min() > 0
    d = (
        t.groupby(keys + ["region"])[fields]
        .mean()
        .groupby(keys)[fields]
        .mean()
        .join(counts)
    )
    d.loc[~keep, fields] = np.nan
    d.loc[~keep, ["cases", "sites"]] = 0
    return d.reset_index()


def scores(t, fields, keys, paired):
    x = t.groupby(keys)
    v = x[fields].mean()
    v["available"] = x[fields[0]].count()
    v["planned"] = x.size()
    v["cases"] = x.cases.sum()
    v["stations_across_cells"] = x.sites.sum()
    if paired:
        for k in ["season", "model", "change", "rebase", "replace"]:
            v[k + "_skill"] = 1 - v[k + "_sq"] / v.target_sq
            v[k + "_gain"] = v.target_rms - v[k + "_rms"]
        v["net_skill"] = 1 - v.model_sq / v.season_sq
        v["cal_fraction"] = v.season_term / v.target_sq
        v["own_fraction"] = v.own / v.target_sq
        v["cross_fraction"] = v.cross / v.target_sq
        v["interaction_fraction"] = v.interaction / v.target_sq
        np.testing.assert_allclose(
            v.full_gain,
            v.season_term + v.correction_term + v.interaction,
            atol=1e-7,
            rtol=0,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            v.model_skill,
            v.cal_fraction + v.change_skill + v.interaction_fraction,
            atol=2e-9,
            rtol=0,
            equal_nan=True,
        )
    else:
        w = v.rmse.unstack("model")
        for k in ["season", "fixed", "short", "week_west"]:
            v["gain_" + k] = w[k].reindex(v.index.droplevel("model")).values - v.rmse
    return v.reset_index()


def groups(t, paired):
    periods = ["a", "b"] if paired else ["year"]
    keys = KEY + (["lag"] if paired else [])
    fields = (
        [
            k
            for k in t.columns
            if k not in periods + keys + ["cases", "sites", "study", "region"]
        ]
        if paired
        else LEVELS
    )
    measures = (
        [
            "model_skill",
            "change_skill",
            "rebase_skill",
            "replace_skill",
            "season_skill",
            "own_fraction",
            "cross_fraction",
            "interaction_fraction",
            "change_gain",
            "model_gain",
        ]
        if paired
        else ["rmse", "gain_season", "gain_fixed", "gain_short", "gain_week_west"]
    )
    overall = []
    geography = []
    pooled_years = []
    for group in GROUPS:
        q = t if group == "nine_regions" else t[t.study == "pacific"]
        p = pooled(q, fields, keys + periods)
        pooled_years.append(p.assign(panel=group))
        score = scores(p, fields, keys, paired)
        leave = []
        for y in YEARS:
            m = p[~p[periods].eq(y).any(axis=1)]
            leave.append(scores(m, fields, keys, paired).assign(omitted=y))
        per = pd.concat(leave, ignore_index=True)
        spread = per.groupby(keys)[measures].agg(["min", "max"])
        spread.columns = ["_".join(idx) for idx in spread.columns]
        vals = score.merge(spread.reset_index(), on=keys, validate="one_to_one")
        overall.append(vals.assign(panel=group, selection="all"))
        subset = p[p.a + 1 == p.b] if paired else p[p.year > 2017]
        overall.append(
            scores(subset, fields, keys, paired).assign(
                panel=group, selection="adjacent" if paired else "after_2017"
            )
        )
        for region, cell in q.groupby("region"):
            z = pooled(cell, fields, keys + periods)
            geography.append(
                scores(z, fields, keys, paired).assign(region=region, panel=group)
            )
    return [
        pd.concat(ls, ignore_index=True) for ls in [overall, geography, pooled_years]
    ]


def read_evidence():
    ledger = load(E / "ledger.json")
    for k, v in ledger["tables"].items():
        assert digest(E / k) == v
    a, b = [
        pd.read_csv(E / (name + ".csv.gz"), float_precision="round_trip")
        for name in ["absolute", "changes"]
    ]
    assert len(a) == 11 * 9 * 8 * 8 * 2 and len(b) == 11 * 36 * 2 * 8 * 2 * 2
    return a, b


def audit(absolute, change):
    s = pd.read_csv(Y / "anomalies/evidence/summary.csv")
    sel = s[s.lag.isin([0, 90]) & s.model.eq("short")]
    keys = ["lag", "support", "endpoint", "selection", "panel", "model"]
    pairs = change[change.model.eq("short")].merge(
        sel, on=keys, validate="one_to_one", suffixes=("", "_old")
    )
    assert len(pairs) == len(sel)
    for k in [
        "target_sq",
        "season_sq",
        "model_sq",
        "season_rms",
        "model_rms",
        "cases",
        "planned",
    ]:
        np.testing.assert_allclose(
            pairs[k], pairs[k + "_old"], atol=1e-6, rtol=0, equal_nan=True
        )
    np.testing.assert_allclose(
        pairs.model_skill, pairs.vs_zero, atol=1e-8, rtol=0, equal_nan=True
    )
    np.testing.assert_allclose(
        pairs.net_skill, pairs.gain_fraction, atol=1e-8, rtol=0, equal_nan=True
    )
    annual = pd.read_csv(Y / "evidence/windows.csv")
    m = absolute.query(
        "support=='standard' and selection=='all' and model in ['season','short','week_west']"
    ).copy()
    m["population"] = m.panel.replace({"nine_regions": "regions"})
    check = m.merge(
        annual,
        on=["population", "model", "endpoint"],
        suffixes=("", "_old"),
        validate="one_to_one",
    )
    assert len(check) == len(m)
    for k in ["rmse", "mse", "mae", "bias", "records"]:
        np.testing.assert_allclose(
            check["cases"] if k == "records" else check[k],
            check["records"] if k == "records" else check[k + "_old"],
            atol=1e-7,
            rtol=0,
        )
    return dict(absolute=len(check), contrasts=len(pairs))


def run():
    a, b = read_evidence()
    results = {}
    for label, d, paired in [("levels", a, False), ("differences", b, True)]:
        general, geo, years = groups(d, paired)
        results[label] = general
        results[label + "_geography"] = geo
        results[label + "_years"] = years
    info = audit(results["levels"], results["differences"])
    clips = pd.read_csv(E / "clipping.csv")
    q = (
        clips.groupby(["kind", "model"])
        .agg(
            negative=("negative", "sum"),
            early_values=("early_values", "sum"),
            minimum=("minimum", "min"),
        )
        .reset_index()
    )
    print(q.to_string(index=False))
    data = dict(
        sources={
            p.name: digest(p)
            for p in [
                HERE / "summarize_changes.py",
                E / "ledger.json",
                Y / "evidence/windows.csv",
                Y / "anomalies/evidence/summary.csv",
            ]
        },
        rechecked=info,
        clipping=q.to_dict("records"),
        tables={k: table(E / (k + ".csv"), v) for k, v in results.items()},
    )
    print(info, write(E / "scores.json", data))


if __name__ == "__main__":
    run()
