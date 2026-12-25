import numpy as np
from orthogonal import residuals, covariance_components


def test_missing_and_weighted():
    rng = np.random.default_rng(123)
    k = np.arange(27) % 4
    mask = rng.integers(0, 10, size=(27, 7)) > 2
    mask[:, 0] = False
    y = rng.normal(50.0, 10.0, (27, 7, 90))
    y[rng.random(y.shape) < 0.03] = np.nan
    base = rng.normal(55.0, 4.0, y.shape)
    fit = base.copy()
    fit[..., :7] = base[..., :7] + 1.0
    for length in (30, 90):
        v = residuals(y, base, fit, length)
        d = covariance_components(v, mask, k)

        def error(z):
            x = np.nanmean((z - y)[..., :length], -1)
            return np.mean(
                [np.sqrt(np.mean(x[mask[:, j], j] ** 2)) for j in range(1, 7)]
            )

        assert np.isclose(error(base) - error(fit), d["gain"])
        assert d["late_add"] == 0.0


def test_reversal_and_centering():
    # A useful correction to the first days can fail once the remaining days enter.
    g = np.ones((4, 2), bool)
    m = np.array([1, 1, 2, 2])
    a = np.ones((4, 2))
    x = np.stack([a, -2 * a, a, a * 0], -1)
    d = covariance_components(x, g, m)
    assert d["early_self"] > 0 and d["early_cross"] < 0 and d["gain"] == -1
    assert d["gain_offset"] == -1 and d["gain_between"] == d["gain_within"] == 0
    for h, name in [([1, 1, -1, -1], "between"), ([1, -1, -1, 1], "within")]:
        d = covariance_components(x * np.array(h)[:, None, None], g, m)
        assert d["gain_" + name] == -1


def test_zero_denominator():
    m = np.ones((3, 1), bool)
    d = covariance_components(np.zeros((3, 1, 4)), m, np.arange(3))
    assert d["gain"] == 0 and d["gain_offset"] == d["gain_within"] == 0
