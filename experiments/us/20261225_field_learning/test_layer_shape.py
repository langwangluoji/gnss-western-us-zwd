"""Exact constraints and independent checks on profile-shape scores."""

import numpy as np
import pytest
from layer_shape import solve, curve, departure, verify, Average, within, shape_score
from domain import utc


def test_closest_curve():
    r = np.linspace(0, 1, 503)
    f = curve(r)
    np.testing.assert_allclose(solve(f), r, atol=3e-16)
    np.testing.assert_allclose(departure(f), 0)
    assert verify(f, solve(f)) < 1e-12
    rng = np.random.default_rng(291)
    y = np.sort(rng.uniform(size=(100, 2)), axis=1)[:, ::-1]
    assert verify(y, solve(y), 100) < 1e-12
    with pytest.raises(ValueError):
        solve([[0.4, 0.6]])
    with pytest.raises(ValueError):
        solve([[1.0, -0.1]])


def test_shape_and_magnitude():
    days = np.arange(300)
    clock = utc("2019-01-01") + 24 * days
    blocks = Average(clock, "2019", draws=100)
    groups = np.stack([days % 4, (days // 30) % 3, days % 2 * 12], axis=1)
    truth = np.stack([0.73 + np.sin(days * 0.7) / 20, 0.55 + 0 * days], -1)
    totals = np.full(len(days), 100.0)
    # Doubling a prediction changes the ground error but keeps the ratios.
    q = np.column_stack([totals, totals[:, None] * truth])
    scale_free = (q * 2)[:, 1:] / (q * 2)[:, :1]
    fc = dict(continued=scale_free[None], column_adaptive=curve(truth[:, 0])[None])
    result, centred, audit = shape_score(totals, truth, fc, groups, blocks)
    stat = result.set_index("name").estimate
    assert stat["continued:ratios_rmse_mm"] < 1e-12
    assert stat["continued:departure_rmse_mm"] < 1e-12
    assert stat["best_exponential:ratios_rmse_mm"] > 0
    assert abs(stat["column_adaptive:departure_gain_mm2"]) < 1e-12
    true = np.mean((totals * departure(truth)) ** 2)
    np.testing.assert_allclose(stat["continued:departure_gain_mm2"], true)
    assert audit["loss_difference"] < 1e-12
    assert centred.set_index("model").loc["continued", "difference_rms_mm"] < 1e-12


def test_centring_removes_group_offsets_and_singletons():
    key = np.array([[0, 0], [0, 0], [2, 12], [2, 12], [2, 12], [1, 0]])
    y = np.array([72, 68, 45, 46, 50, 99])
    est = np.stack([y + key[:, 0], y + 3 * key[:, 0]], axis=0)
    out = within(key, y, est)
    assert out["centred_n"] == 5 and out["groups"] == 2
    assert out["difference_rms_mm"] < 1e-12

    extra = np.vstack([key, [[0, 18], [0, 18]]])
    y2 = np.r_[y, [20, 5]]
    f2 = np.column_stack([est, [[0, 2], [8, 6]]])
    assert within(extra, y2, f2) == out
