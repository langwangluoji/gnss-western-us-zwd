import numpy as np
from scipy.optimize import check_grad
from reliability import basis, sufficient, loss, estimate, covariates, CORNERS
from western_inputs import mask, BEGIN


def test_forward_basis():
    a = np.array([[[1.0, 2.0, 3.0], [100.0, 0.0, 10.0]]])
    d = np.array([[3.0, -11.0]])
    for count, bits in CORNERS.items():
        b = basis(a, d, count)
        raw = np.concatenate([a, np.abs(d)[..., None]], -1)[..., :count]
        t = raw / (raw + np.array([50.0, 0.5, 10.0, 10.0])[:count])
        expected = np.where(bits, t[..., None, :], 1 - t[..., None, :]).prod(-1)
        np.testing.assert_allclose(expected, b, rtol=1.0e-14)
        np.testing.assert_allclose(b.sum(-1), 1.0)


def test_reliability_gram_and_boundary():
    rng = np.random.default_rng(291)
    k = rng.normal(size=(121, 26)) * 60
    f = k + rng.normal(size=k.shape) * 12
    features = rng.random((*k.shape, 3)) * [80.0, 1.0, 15.0]
    y = k + 0.25 * (f - k) + rng.normal(size=k.shape) * 5
    y[rng.uniform(size=y.shape) < 0.25] = np.nan
    y[:100, 2] = np.nan
    for num in (0, 2, 4):
        x = rng.random(2**num)
        G, *_ = sufficient(y, k, f, features, num)
        scalar = 0.35 if num else None
        test = lambda v: loss(v, G, scalar)
        assert check_grad(lambda v: test(v)[0], lambda v: test(v)[1], x) < 0.00001
        result = estimate(y, k, f, features, num, scalar)
        if num == 0:
            assert abs(result.coefficient[0] - 0.25) < 0.03
        assert result.gradient < 1e-5 and result.sites == 25
        p, w = result.apply(features, k, f)
        assert np.all((p - k) * (p - f) <= 1.0e-9)
        assert (w >= 0).all() and (w <= 1).all()
    assert estimate(y, k, k + 0.1 * (f - k)).coefficient[0] == 1
    assert estimate(y, k, k - (f - k)).coefficient[0] == 0


def test_regional_mask_and_order():
    rng = np.random.default_rng(991)
    g = rng.normal(size=(64, 8)) * 0.2
    g[-1] = g[0]
    z = rng.uniform(0, 200, size=(500, 64))
    group = np.arange(64) % 8
    time = BEGIN + np.arange(336, 500, 4)
    sample, index, ids = mask(g, z, group, time, 4)
    assert np.all(~np.isfinite(sample["z"][:, ids]))
    original = covariates(g, sample["q"], sample["z"][time - BEGIN])
    z[:, ids] *= 100.0
    changed, _, _ = mask(g, z, group, time, 4)
    assert not np.isfinite(changed["z"][:, ids]).any()
    np.testing.assert_array_equal(
        covariates(g, changed["q"], changed["z"][time - BEGIN]), original
    )
    active = np.flatnonzero(group != 4)
    r = ids[1]
    d = np.linalg.norm(g[active, :2] - g[r, :2], axis=1)
    subset = active[np.argsort(d, kind="stable")[:8]]
    height = 3 * (g[subset, 2] - g[r, 2])
    expected = np.std(
        z[time - BEGIN][:, subset] * np.exp(np.clip(height / 2.2, -1, 1)), axis=1
    )
    np.testing.assert_allclose(original[:, 1, 0], d.min() * 1000)
    np.testing.assert_allclose(original[:, 1, 1], abs(height[0]))
    np.testing.assert_allclose(original[:, 1, 2], expected)
