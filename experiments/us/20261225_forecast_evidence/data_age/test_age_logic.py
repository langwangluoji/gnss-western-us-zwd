"""Shape, timing, paired scoring and public arithmetic, no archive reads."""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from ages import (
    LEADS,
    AGES,
    OFFSET,
    RULES,
    responses,
    starting_curve,
    retained,
    metrics,
    donor_dates,
    collapse,
    observed,
    paired,
)

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"


def synthetic(year=2017):
    n = len(pd.date_range(f"{year}-01-01", f"{year}-12-31")) - 90
    q = np.arange(n + 89)[:, None] + np.arange(2)[None] + 10
    s = np.lib.stride_tricks.sliding_window_view(q, 90, axis=0)
    f = s.astype(float)
    f[..., :7] += (np.arange(n)[:, None, None] + 1) * 10 + np.arange(1, 8)[
        None, None, :
    ]
    return dict(season=s, short=f, week_west=f)


def test_no_read_after_origin():
    x = synthetic()
    p = starting_curve(x)
    a = responses(x, "short")
    k = 98
    for i, d in enumerate(AGES):
        f = x["short"][k + OFFSET - d, :, :]
        fresh = a[k, :, :, i] + p[k, :, :7]
        np.testing.assert_array_equal(f[:, d : d + 7], fresh)
        copy = {key: value.copy() for key, value in x.items()}
        copy["short"][k + OFFSET - d + 1 :, :, :7] += 9999
        np.testing.assert_array_equal(
            responses(copy, "short")[k, :, :, i], a[k, :, :, i]
        )
    assert np.all(a[..., 7:] == 0)


def test_matched_dates():
    for y in range(2018, 2026):
        i, j = donor_dates(y)
        x = pd.date_range(f"{y}-01-13", f"{y}-12-31")
        z = pd.date_range(f"{y-1}-01-13", f"{y-1}-12-31")
        pairs = {tuple(z[r : r + 8].strftime("%m%d")): r for r in range(len(z) - 90)}
        m = [
            (k, pairs.get(tuple(x[k : k + 8].strftime("%m%d"))))
            for k in range(len(x) - 90)
        ]
        k, l = zip(*[(a, b) for a, b in m if b is not None])
        np.testing.assert_array_equal(i, k)
        np.testing.assert_array_equal(j, l)


def test_masked_average():
    n = 275
    y = np.ones((n, 2, 90)) * 100
    y[12:18, :, 0:6] = np.nan
    y[-1, :, 25:] = np.nan
    example = synthetic()
    v = responses(example, "short")
    t, valid = observed(y, np.array([190, 179]))
    z, a, c = collapse(t, valid, v)
    assert np.all(c[:, 1] == 0)
    assert c[0, 0, 2] == 24 and z[0, 0, 2] == 100
    assert a[0, 0, 2, 0] == 137 / 24 and a[0, 0, 2, 1] == 0
    d = metrics(z, a, c, AGES)
    assert d.sites.eq(1).all()
    for j, col in enumerate(LEADS):
        good = retained(c, "standard")[:, 0, j]
        for i, delay in enumerate(AGES):
            val = d[
                (d.endpoint == col) & d.delay.eq(delay) & d.support.eq("standard")
            ].iloc[0]
            expected = (z[good, 0, j] - a[good, 0, j, i]) ** 2
            np.testing.assert_allclose(val.rmse, np.sqrt(expected.mean()), atol=1e-8)


def test_paired_zero():
    both = []
    for y in [2017, 2018]:
        x = synthetic(y)
        truth = x["short"].copy()
        truth[..., :7] += y - 2017
        x["short"] = truth
        obs, valid = observed(truth, np.array([365, 365]))
        both.append(
            dict(
                names=["A", "B"],
                year=y,
                valid=valid,
                y=obs,
                short=responses(x, "short"),
            )
        )
    q = paired(*both, "short")
    assert q[q.delay == 0].mse.max() < 1e-20 and q[q.delay == 12].mse.min() > 0


def test_age_evidence():
    ledger = json.loads((E / "receipt.json").read_bytes())
    assert (
        ledger["checks"]["original_trajectories"] == 135
        and ledger["checks"]["original_scores"] == 297
    )
    assert ledger["checks"]["max_mm"] < 1.0e-7
    for k, h in ledger["files"].items():
        assert hashlib.sha256((E / (k + ".csv")).read_bytes()).hexdigest() == h
    for name in ["annual", "earlier", "contrasts"]:
        g = pd.read_csv(E / f"{name}_grouped.csv")
        v = pd.read_csv(E / f"{name}_mean.csv")
        keys = ["panel", "support", "delay", "model", "endpoint"]
        u = g.groupby(keys)[["rmse", "bias", "mse", "mae"]].mean()
        np.testing.assert_allclose(
            v.set_index(keys).loc[u.index, u.columns],
            u,
            atol=1e-8,
            rtol=0,
            equal_nan=True,
        )
        if name == "contrasts":
            c = g.groupby(keys).target_sq.mean()
            np.testing.assert_allclose(
                v.set_index(keys).loc[u.index, "skill"],
                1 - u.mse / c,
                atol=1e-9,
                rtol=0,
                equal_nan=True,
            )
    z = pd.read_csv(E / "annual.csv")
    keys = ["year", "study", "region", "model", "endpoint", "support"]
    p = z.set_index(keys + ["delay"]).rmse.unstack()
    np.testing.assert_array_equal(p[7], p[12])
    report = pd.read_csv(E / "intervals.csv")
    assert report.groupby(["model", "mode", "panel"]).size().eq(52).all()
    checks = report[report["mode"] == "combined"]
    for panel in ["nine_regions", "pacific"]:
        sub = z[z.support == "standard"]
        if panel == "pacific":
            sub = sub[sub.study == "pacific"]
        p = (
            sub.groupby(["model", "endpoint", "year", "delay", "region"])
            .rmse.mean()
            .groupby(["model", "endpoint", "year", "delay"])
            .mean()
            .unstack()
        )
        for row in checks[checks.panel == panel].itertuples():
            t = p.loc[(row.model, row.endpoint)]
            q = t[row.reference_age] - t[row.forecast_age]
            assert abs(q.mean() - row.gain) < 1.0e-8
            assert (q > 1.0e-8).sum() == row.positive
            assert abs(row.gain - row.critical * row.sd - row.sim_low) < 1.0e-8
            assert abs(row.gain + row.critical * row.sd - row.sim_high) < 1.0e-8
