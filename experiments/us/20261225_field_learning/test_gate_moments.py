import numpy as np
from gate_moments import moment
from resampling import Blocks


def test_gating_identifies_time_and_site_allocation():
    rng = np.random.default_rng(33)
    n, s = 200, 9
    geo = rng.normal(size=(s, 3))
    b = Blocks(np.arange(n) * 24, geo, draws=153)
    k = rng.normal(size=(n, s))
    f = k + rng.normal(size=(n, s))
    y = k + rng.normal(size=(n, s))
    y[100:110, :2] = np.nan
    static = np.broadcast_to(rng.random(size=s), y.shape)
    a = 0.32
    first = moment(b, y, k, f, static, a)
    np.testing.assert_allclose(first["within"], 0.0, atol=2.0e-11)
    np.testing.assert_allclose(first["site"], first["gain_over_scalar"], atol=2.0e-11)
    active = rng.random(size=(n, s))
    result = moment(b, y, k, f, active, a)
    m = np.nanmean(np.where(np.isfinite(y), active, np.nan), 0)

    def r(v):
        return np.sqrt(np.nanmean((k + v * (f - k) - y) ** 2, axis=0))

    d = r(active) + r(a)
    site = np.mean((r(a) ** 2 - r(m) ** 2) / d)
    time = np.mean((r(m) ** 2 - r(active) ** 2) / d)
    np.testing.assert_allclose(
        [site, time], [result["site"][0], result["within"][0]], atol=2.0e-12
    )
    assert result["within_penalty"].max() <= 1.0e-9
    target = moment(b, y, k, k, active, a)
    np.testing.assert_allclose(target["gain_over_scalar"], 0.0)
    # Rounding at a saturated gate is admissible, substantive extrapolation is not.
    saturated = 1.0 + np.finfo(float).eps * 3 + np.zeros_like(active)
    pure = moment(b, y, k, f, saturated, 1.0)
    np.testing.assert_allclose(pure["gain_over_scalar"], 0.0, atol=1.0e-12)
    with np.testing.assert_raises(AssertionError):
        moment(b, y, k, f, saturated + 1.0e-7, 1.0)
