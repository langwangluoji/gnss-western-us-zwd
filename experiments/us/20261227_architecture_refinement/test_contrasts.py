"""Synthetic checks for the physical-group spatial diagnostics."""

import contrasts as c
import numpy as np
import pytest


def test_matched_months_and_pooled_loss():
    month = np.repeat([0, 1], 7)
    obs = np.arange(14, dtype=float)
    obs[[0, 7, 8]] = np.nan
    # The last month has five valid reports and is excluded in both scores.
    x = np.stack([obs, obs + 10, 2 * obs - 5])[..., None]
    ok, raw, centered = c.monthly(x, month, 6)
    np.testing.assert_array_equal(np.flatnonzero(ok), np.arange(1, 7))
    np.testing.assert_allclose(raw[:, ~ok], 0)
    np.testing.assert_allclose(centered.sum(1), 0)
    np.testing.assert_allclose(centered[1], centered[0])
    m = c.moments(centered, ok)
    np.testing.assert_allclose(m["rmse"][:2], [0, np.std(np.arange(6))])
    # Square root follows the mean squared loss across fits and layouts.
    np.testing.assert_allclose(m["rmse"][-1], np.std(np.arange(6)) / np.sqrt(2))
    np.testing.assert_allclose(m["semivariance_ratio"], [1, 4, 2.5])
    x[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="mask"):
        c.monthly(x, month, 6)


def test_midpoint_crossed_draws():
    ts = np.array([0, 24, 14 * 24, 15 * 24])
    q = np.array([[0.19, 0], [0.21, 0], [0.20, 0], [0.01, 0], [0.02, 0]])
    i, j = np.array([0, 1, 3]), np.array([1, 2, 4])
    block = c.Blocks(ts, q, draws=25)
    ok = np.ones((4, 3), bool)
    ok[0, 0] = False
    loss = np.arange(12).reshape(4, 3) * ok
    actual, groups = c.paired_draws(block, q, i, j, ok, loss)
    assert groups == 2
    mult, index = block.pair_weights(q, i, j, "midpoint")
    np.testing.assert_array_equal(index, [1, 1, 0])
    w = block.B[:, block.t, None] * mult[:, None, index]
    expected = np.sqrt((loss * w).sum((1, 2)) / (ok * w).sum((1, 2)))
    np.testing.assert_allclose(actual, expected)


def test_graph_energy_and_spatially_constant_error():
    rng = np.random.default_rng(17)
    q = rng.uniform(0, 0.5, (16, 2))
    y = rng.normal(size=(12, len(q)))
    y[0, 1] = np.nan
    fields = np.stack([y, y + 2])
    out = c.spectrum_scores(q, fields, np.repeat([0, 1], 6))
    np.testing.assert_allclose(out["raw"][:, 0, 2], [4, 0, 0, 0, 4], atol=1e-10)
    np.testing.assert_allclose(out["within_month"][:, 0, 2], 0, atol=1e-10)


def test_interval_family():
    x = np.arange(9, dtype=float)
    base = 6.0 + 0.001 * x
    rows = c.intervals({"111": base, "b": base + 0.1 * x - 0.5, "sham": base + np.cos(x)})
    np.testing.assert_allclose(rows.estimate, [-0.5, 1.0])
    assert (rows.valid_draws == 8).all()
    assert rows.critical.nunique() == 1
    assert (rows.sim_hi >= rows.estimate).all()
    assert (rows.sim_lo <= rows.estimate).all()


def test_layout_pooling_and_signed_contrast():
    rows = c.pd.DataFrame(dict(seed=[17] * 3, layout=["a", "b", "c"], hi=25, rmse=[1.0, 2.0, 3.0]))
    frame = c.differences(
        [rows.assign(model="111"), rows.assign(model="b", rmse=1.0)], ["hi"], "rmse"
    )
    pooled = frame.query("layout == 'pooled' and model == 'b'")
    np.testing.assert_allclose(pooled.delta, 1 - np.sqrt(14 / 3))


def test_reject_other_paths():
    with pytest.raises(ValueError, match="model names"):
        c.run(["../other"], c.WORK)
    with pytest.raises(ValueError, match="output directory"):
        c.run(["111"], c.OLD)
