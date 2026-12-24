"""Numerical and data-separation checks for the two supplementary releases."""

import numpy as np
import pandas as pd
import pytest
from projection import (
    features,
    columns,
    moments,
    risk,
    slope,
    earlier_scores,
    calibrate,
    path,
    updates,
    BANDS,
    METHODS,
)
from recount import direct


def test_station_weighted_risk_and_gradient():
    rng = np.random.default_rng(377)
    levels = []
    m = []
    for dims in ((47, 3), (72, 11), (51, 15)):
        x = rng.normal(2, 10, dims)
        e = rng.normal(size=dims) + 0.37 * x
        keep = rng.uniform(size=dims) > 0.25
        levels.append((x, e, keep))
        m.append(moments(x, e, keep))

    def loop(b, penalized):
        r = []
        for x, y, k in levels:
            a = []
            for i in range(x.shape[1]):
                u = x[k[:, i], i]
                v = y[k[:, i], i]
                s = np.sqrt(1e-12 + np.mean((v - b * u) ** 2))
                if penalized:
                    s += 0.5 * b * b * np.mean(u**2) / np.sqrt(np.mean(v**2) + 1e-12)
                a.append(s)
            r.append(np.mean(a))
        return np.mean(r)

    beta, descent = slope(m)
    assert 0 < beta < 0.37
    assert abs((loop(-1e-6, False) - loop(1e-6, False)) / 2e-6 - descent) < 1e-6
    assert loop(beta, True) < min(loop(beta + k, True) for k in [-1e-4, 1e-4, -beta])
    for b in [-0.1, 0.25, 0.5]:
        assert np.isclose(np.mean([risk(t, b).mean() for t in m]), loop(b, False))
    assert slope(m[:1])[0] == 0
    assert slope([np.array([[1.0, 0.0, 0.0]])] * 2) == (0.0, 0.0)
    assert slope([np.array([[4.0, 2.0, 1.0]])] * 2)[0] == 0.5


def dates(y):
    return (
        pd.date_range(f"{y}-01-01", f"{y}-12-31") - pd.Timestamp("2000-01-01")
    ).days.to_numpy()


def test_causal_season_removal_and_lag():
    coef = np.arange(15).reshape(5, 3)
    h = {
        y: dict(days=dates(y), query=columns(dates(y)) @ coef)
        for y in range(2016, 2020)
    }
    h[2019]["query"] += 211
    o = dates(2020)
    honest = columns(o) @ coef
    x = features(h, 2020, o, honest + 13, "query")
    np.testing.assert_allclose(x["centered"], 13)
    np.testing.assert_allclose(x["lag"][59] + honest[59], h[2019]["query"][58])
    np.testing.assert_allclose(x["lag"][-1] + honest[-1], h[2019]["query"][-1])
    with pytest.raises(AssertionError):
        features({**h, 2021: {}}, 2020, o, honest, "query")


def test_band_alignment_and_previous_year_only():
    rng = np.random.default_rng(7)
    h = {}
    for yr in range(2013, 2018):
        days = dates(yr)
        a = rng.normal(size=(len(days), 4))
        h[yr] = dict(
            days=days, pseudo=a, reference_obs=a + 20, reference_calendar=a * 0 + 20
        )
    scores = earlier_scores(h, 2018)
    with pytest.raises(AssertionError):
        earlier_scores(h, 2017)
    with pytest.raises(AssertionError):
        calibrate(scores, 2017)
    m, n = scores[2016, 8, "raw"]
    assert n == (366 - 90) * 4
    first = h[2016]["reference_obs"][:, 0] - 20
    actual = np.array([np.mean(first[j + 8 : j + 31]) for j in range(366 - 90)])
    np.testing.assert_allclose(
        m[0],
        [np.mean(actual**2), np.mean(first[:-90] * actual), np.mean(first[:-90] ** 2)],
    )
    cols = {name: np.ones((10, 2)) for name in METHODS}
    b = {(arm, k): (-2.0 if k == 8 else 0.25) for arm in METHODS for k, _ in BANDS}
    init = np.ones((10, 2, 90))
    pred = path(init, updates(cols, b), "raw")
    assert np.all(pred[..., :7] == 1) and np.all(pred[..., 7:30] == 0)
    assert np.all(pred[..., 30:] == 1.25) and np.all(init == 1)


def test_direct_reread_dates():
    n = 365
    y = np.broadcast_to(np.arange(n + 90, dtype=float)[:, None], (n + 90, 3)).copy()
    y[31, 0] = np.nan
    y[10:90, 1] = np.nan
    calc = direct(y, np.array([True, True, False]), 31, 90)
    days = np.broadcast_to(np.arange(n + 90)[:, None], y.shape)
    v = calc(days, "season")
    assert v["rmse"] == 0 and v["sites"] == 2 and v["records"] < 730
    assert calc(days + 4, "calendar")["rmse"] == pytest.approx(4)
    assert calc(days[:-90] + 2, "persistence")["bias"] < 0


def test_physical_folds_and_normalized_score():
    from projection_history import folds
    from projection_verify import Updated, annual, TESTS
    from test_score_calendar import synthetic
    from transfer_ci import sample

    ids = np.array(["A", "B", "C", "D", "E", "B", "F", "A", "G", "D", "H"])
    k = folds("west", ids)
    assert np.array_equal(k, folds("west", ids))
    assert len(np.unique(k)) == 4
    for label in np.unique(ids):
        assert len(np.unique(k[ids == label])) == 1
    f = synthetic()
    rng = np.random.default_rng(713)
    sig = rng.normal(size=(f.n, f.m, 4))
    sig[..., 3] = sig[..., 0] + sig[..., 2]
    p = Updated(
        f, dict(update=0.15 * np.repeat(sig[:, :, None, :], 2, axis=2), signal=sig)
    )
    a, m = annual(p, "standard")
    assert len(m) == 8
    np.testing.assert_allclose(m.cross - m.cost, m.mse_gain, atol=1e-10)
    gain, draws = sample(p, TESTS, "cpu", 90, reps=53)
    assert draws.shape == (53, 4)
    assert np.isfinite(draws).all()
    r = a.pivot(index="endpoint", columns="model", values="rmse")
    np.testing.assert_allclose(
        gain, [r.at[e, x] - r.at[e, y] for x, y, e in TESTS], atol=1e-10
    )
