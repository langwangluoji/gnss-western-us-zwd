"""Analytic and archived reference tests. No access to local forecast data is needed."""

import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from paired_means import (
    CAL,
    COLUMNS,
    COMPARISON,
    mask,
    difference,
    relative_changes,
    annual,
)

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"
EXP = HERE.parents[1]


def example():
    v = np.ones((36, 3, 90))
    vals = {k: v.copy() * (j + 1) for j, k in enumerate(CAL)}
    vals["original"] = np.where(np.arange(90) < 7, v * 7.0, v * 22.0)
    vals["obs"] = v * 10.0
    return dict(
        names=np.array(["a", "b", "c"]), nobs=np.array([300, 181, 179]), values=vals
    )


def test_splice_and_support():
    x = example()
    w = x["values"]
    w["obs"][:, :2, 0] = np.nan
    w["obs"][:10, 1, 1:8] = np.nan
    t, m, _ = annual(w, x["nobs"])
    assert (
        m[:, 0].all()
        and not m[:, 2].any()
        and not m[:, 1, 0].any()
        and m[:, 1, 1].all()
    )
    z = pd.DataFrame(t)
    other = z[z.support == "complete"]
    assert other.sites.eq(0).all()
    s = z[(z.endpoint == "D1-30") & (z.support == "standard")].set_index("model")
    assert s.records.eq(36).all() and s.sites.eq(1).all()
    assert abs(s.at["week_S", "rmse"] - (10 - (6 * 7 + 23 * 2) / 29)) < 1e-12
    assert abs(s.at["firstH_M", "rmse"] - (10 - (6 * 1 + 23 * 4) / 29)) < 1e-12


def test_cutoffs():
    x = np.array([[24, 23, 30]] * 30)
    assert list(mask(x, 30).sum(0)) == [30, 0, 30]
    assert list(mask(x, 30, True).sum(0)) == [0, 0, 30]
    assert not mask(x[:-1], 30).any()


def test_pair():
    a = example()
    b = example()
    b["values"]["obs"] += 3
    b["values"]["obs"][:, :, 2] = np.nan
    b["values"]["M"] += 2
    b["values"]["original"] += 6
    ix = np.arange(36)
    s = pd.DataFrame(relative_changes(a, b, ix, ix))
    d = s[(s.background == "M") & (s.endpoint == "D1-30")].iloc[0]
    assert d.sites == 2
    assert abs(d.observed_mse - 4.5) < 1.0e-10
    assert abs(d.season_mse - 0.5) < 1.0e-10
    assert abs(d.combined_mse - (3.0 - (6 * 6 + 23 * 2) / 29) ** 2 / 2) < 1.0e-10
    assert abs(d.correction_mse - (3.0 - (6 * 4) / 29) ** 2 / 2) < 1.0e-10
    assert abs(d.pairing + 2.0 * 2.0 * (6 * 4) / 29 / 2) < 1.0e-10


def test_all_comparisons():
    x = np.arange(7 * len(COLUMNS)).reshape(7, -1)
    v = difference(x)
    assert v.shape == (7, 11) and len(set(COMPARISON)) == 11
    for i, (a, b, _, _) in enumerate(COMPARISON):
        assert np.array_equal(x[:, COLUMNS.index(a)] - x[:, COLUMNS.index(b)], v[:, i])


def test_static_summary():
    surface = pd.read_csv(E / "surfaces.csv")
    assert len(surface) == 412 and surface.native.sum() == 345
    assert (
        surface.loc[surface.native, "computed"]
        == surface.loc[surface.native, "accepted"]
    ).all()
    assert surface.maximum_mm.max() == 0
    doc = json.loads((E / "summary.json").read_bytes())
    for key, h in doc["summary"].items():
        assert hashlib.sha256((E / (key + ".csv")).read_bytes()).hexdigest() == h
    pts = pd.read_csv(E / "levels.csv").query("support=='standard'")
    ci = pd.read_csv(E / "intervals.csv").query("mode=='combined'")
    assert len(ci) == 44
    for (pop, ep), t in pts.groupby(["panel", "endpoint"]):
        scores = t.set_index("model").rmse
        frame = ci[(ci.panel == pop) & (ci.endpoint == ep)]
        for r in frame.itertuples():
            assert abs(scores[r.baseline] - scores[r.model] - r.gain) < 2.0e-9
            assert abs(r.sim_low - r.gain + r.sd * r.critical) < 1.0e-8
    for name in ["H", "S", "T", "M"]:
        sample = pd.read_csv(E / "changes.csv").query("background==@name")
        expected = sample.season_skill + sample.correction_skill + sample.pairing_ratio
        np.testing.assert_allclose(
            sample.combined_skill, expected, rtol=0.0, atol=1.0e-9
        )


def test_against_earlier_calendar_study():
    base = pd.read_csv(EXP / "20261225_calendar90/evidence/annual.csv").rename(
        columns={"panel": "region"}
    )
    t = pd.read_csv(E / "by_list.csv").query(
        "support=='standard' and study=='calendar'"
    )
    xl = dict(
        H="harmonic",
        S="season",
        T="twelve",
        M="calendar",
        week_M="early",
        week_S="project_early",
    )
    sub = t[t.model.isin(xl)].copy()
    sub["model"] = sub.model.map(xl)
    s = base.merge(
        sub,
        on=["model", "region", "endpoint", "year"],
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    assert len(s) == len(sub) == 432
    for k in ["rmse", "mse", "bias", "mae", "sites", "records"]:
        np.testing.assert_allclose(s[k + "_a"], s[k + "_b"], rtol=0.0, atol=1.0e-6)
