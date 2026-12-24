"""Analytical checks for the extra window decomposition and simultaneous family."""

import numpy as np
from aggregation import STARTS, all_trailing, decompose, prefix


def test_quadratic_interaction():
    rng = np.random.default_rng(41)
    e = rng.normal(size=(43, 10, 90))
    d = rng.normal(size=e.shape)
    for k in (1, 3, 7, 30, 60):
        result = decompose(e, d, k, np.ones(e.shape[:2], bool))
        loss = ((e.mean(-1)) ** 2 - ((e - d).mean(-1)) ** 2).mean()
        np.testing.assert_allclose(result["total"], loss)
        np.testing.assert_allclose(
            result["total"],
            result["early_only"] + result["late_only"] + result["interaction"],
        )


def test_early_signal_dilution():
    e = np.zeros((4, 3, 90))
    e[:, :, :7] = 2.0
    out = decompose(e, e, 7, np.ones(e.shape[:2], bool))
    np.testing.assert_allclose(out["total"], 4.0 * (7 / 90) ** 2)
    np.testing.assert_allclose(out["early_cross"], 0.0)
    e[:, :, 7:] = 1.0
    d = e.copy()
    d[:, :, 7:] = 0.0
    out = decompose(e, d, 7, np.ones(e.shape[:2], bool))
    np.testing.assert_allclose(out["early_cross"], 4.0 * 7.0 * 83.0 / 90**2)
    np.testing.assert_allclose(out["after_early"], 0.0, atol=1.0e-10)


def test_advance_index():
    x = np.arange(1, 91).reshape((1, 1, -1))
    assert len(STARTS) == 267
    for k, j in STARTS:
        v = all_trailing(prefix(x), k)
        assert v[0, 0, j - 1] == sum(range(j, j + k))
