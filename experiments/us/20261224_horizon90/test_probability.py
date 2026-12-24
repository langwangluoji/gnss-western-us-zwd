"""Numerical checks of censored forecasts and calibration units."""

import numpy as np
from probability import (
    GRID,
    empirical_crps,
    rectified_gaussian,
    independent_sd,
    intervals,
)
from scipy.special import ndtri


def discrete(a, y):
    return np.abs(a - y).mean() - 0.5 * np.abs(a[:, None] - a[None, :]).mean()


def test_empirical_crps():
    rng = np.random.default_rng(55)
    q = np.sort(np.r_[-3.0, -3.0, 0.0, rng.normal(size=64)])
    mu = rng.uniform(-3, 30, (11, 12))
    sd = rng.uniform(1, 40, mu.shape)
    y = np.maximum(0, rng.uniform(-9, 70, size=mu.shape))
    actual = empirical_crps(mu, sd, y, q)
    check = np.zeros_like(y)
    for i in np.ndindex(y.shape):
        check[i] = discrete(np.maximum(0, mu[i] + sd[i] * q), y[i])
    np.testing.assert_allclose(check, actual, atol=1e-10)


def test_gaussian_scores():
    u = (np.arange(100001) + 0.5) / 100001
    v = ndtri(u)
    for mu, s, y in [
        (5.0, 20.0, 0.0),
        (155.0, 19.0, 150.0),
        (-12.0, 8.0, 10.0),
        (30.0, 60.0, 140.0),
    ]:
        a = rectified_gaussian(mu, s, y)
        b = empirical_crps(mu, s, y, v)
        np.testing.assert_allclose(a, b, atol=5.0e-5)


def test_interval_width_and_indexing():
    d = {"rms": np.ones(90), "q": np.tile(ndtri(GRID), (90, 1))}
    for level in [50, 80, 90, 95]:
        lo, hi = intervals(d, "D30", 100, 10, level)
        assert (
            abs(hi - (100 + ndtri(0.5 + level / 200) * 10)) < 1.0e-9
            and abs(hi + lo - 200) < 1.0e-9
        )
        np.testing.assert_allclose(
            independent_sd(d, np.full((95, 2), 16.0), 1, 90), 16 / np.sqrt(90)
        )
    first = np.arange(95.0)[:, None] + 1
    np.testing.assert_array_equal(independent_sd(d, first, 1, 1)[:, 0], np.arange(2, 7))
