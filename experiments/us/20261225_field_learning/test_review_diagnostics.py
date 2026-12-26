"""Defense against overlapping histories, scale leakage and wrong pair moments."""

import numpy as np
from review_crossfit import split, scale_for, evaluate
from review_structure import moments, endpoint
from resampling import Blocks, Macro


def test_purged_disjoint():
    ts = np.arange(180) * 48
    folds = list(split(ts))
    assert all(len(f) == 83 and len(k) == 90 for _, f, k in folds)
    assert np.array_equal(
        np.sort(np.concatenate([k for _, f, k in folds])), np.arange(180)
    )
    for _, f, k in folds:
        assert np.abs(ts[f, None] - ts[k]).min() > 342


def test_scale_frozen_on_scored_half():
    ts = np.arange(180) * 48
    y = np.ones((180, 9, 7))
    bank = {17: (np.zeros_like(y), np.ones_like(y), None, None, None)}
    data = {"layout": (None, None, bank)}
    for _, f, k in split(ts):
        copy = y.copy()
        copy[k] = 1e6
        np.testing.assert_array_equal(scale_for(data, copy, f), np.ones(7))


def test_field_law_and_width():
    rng = np.random.default_rng(930)
    q = rng.normal(size=(10, 8)) * 0.01
    g = rng.normal(size=(20, 8)) * 0.01
    active = np.ones((1, 20), bool)
    y = np.ones((1, 10, 7))
    bank = {
        17: (
            y,
            np.ones_like(y),
            np.broadcast_to(np.eye(7), (1, 10, 7, 7)),
            np.zeros((1, 10, 7, 2)),
            np.zeros_like(y),
        )
    }
    weights = np.zeros((7, 8))
    weights[:, -1] = 0.5
    result = list(
        evaluate(
            q,
            y,
            {"layout": (g, active, bank)},
            [0],
            np.ones(7),
            {"constant": weights},
            "test",
        )
    )
    site, neural, mix = result
    assert site["nll"] == neural["nll"] and site["coverage6"] == mix["coverage6"] == 1.0
    np.testing.assert_allclose(mix["width0"] / site["width0"], np.sqrt(1 + 0.5 * 9))
    np.testing.assert_allclose(
        mix["nll"] - site["nll"], (9 * np.log(0.5) + np.log(5.5)) / 20
    )


def test_increment_closure_and_symmetric_correlation():
    rng = np.random.default_rng(18)
    a, b, c, d = rng.normal(size=(4, 128))
    result = moments(a, b, c, d)
    for k, u, v in [("rho_y", a, b), ("rho_m", c, d), ("rho_e", a - c, b - d)]:
        np.testing.assert_allclose(
            result[k], np.corrcoef(np.r_[u, v], np.r_[v, u])[0, 1], atol=1e-13
        )
    np.testing.assert_allclose(
        result["increment_rmse"], np.mean(((c - d) - (a - b)) ** 2) ** 0.5
    )
    np.testing.assert_allclose(
        result["observed"], sum(result[k] for k in ("predicted", "residual", "cross"))
    )


def test_exact_weighting():
    rng = np.random.default_rng(41)
    ts = np.arange(34) * 48
    q = rng.normal(size=(16, 2))
    e = rng.normal(size=(34, 16, 7))
    e[1:, 0] = np.nan
    blocks = Blocks(ts, q, draws=100)
    obs = np.isfinite(e)
    one = Macro(blocks, obs[:, :, :1], 2)
    expected = Macro(blocks, obs, 2).evaluate(e)[:, 0, 0, 0]
    np.testing.assert_allclose(endpoint(e[:, :, 0], one), expected)
