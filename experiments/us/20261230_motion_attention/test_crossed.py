"""Reconstruct signed reads and test the symmetric response split."""

import numpy as np
from types import SimpleNamespace
from crossed_read import effects, statistical, gate_value
from world import MEAN, NOISE, SD, layout, draw, conditional


def test_conditional_components_with_true_parameters():
    grid = layout(213, "cluster", "block")
    sample = draw(grid, [901, 328], 16)
    cfg = SimpleNamespace(
        mean=MEAN, variance=SD**2, length=85, lifetime=12, noise_variance=NOISE**2
    )
    idx = layout(213, "cluster", "spread").mask[grid.mask]
    bits = statistical(grid, sample.obs, cfg, idx)
    p, u, v, post, lin, *_ = conditional(grid, sample.obs)
    np.testing.assert_allclose(bits["full"].ravel(), 2 * p - 1, atol=1e-10)
    np.testing.assert_allclose(bits["a"] + bits["full"] * bits["b"], post, atol=1e-10)
    np.testing.assert_allclose(bits["a"] + bits["b"], u, atol=1e-10)
    np.testing.assert_allclose(bits["a"] - bits["b"], v, atol=1e-10)
    np.testing.assert_allclose(bits["linear"], lin, atol=1e-10)
    other = sample.obs.copy()
    other[:, grid.mask & ~layout(213, "cluster", "spread").mask] += 10
    changed = statistical(grid, other, cfg, idx)
    np.testing.assert_allclose(bits["shared"], changed["shared"], atol=1e-11)


def test_gate_permutation_and_relabeling():
    c1, c2 = np.array([[1.0, 0.4], [0.4, 1.0]]), np.array([[1.0, 0.02], [0.02, 1.0]])
    y = np.array([[1.0, 1.0], [1.0, -1.0]])
    g = gate_value(c1, c2, y)
    assert g[0] > 0 > g[1]
    np.testing.assert_allclose(g, -gate_value(c2, c1, y))
    np.testing.assert_allclose(g, gate_value(c1, c2, y[:, ::-1]))


def test_product_response_symmetric_exact_and_frozen():
    rng = np.random.default_rng(8712)
    a, b, m = rng.normal(size=(3, 2, 9, 8, 7))
    g = rng.uniform(-1, 1, (2, 9, 8, 1))
    u = effects(a, b, g, m)
    v = effects(a[::-1], -b[::-1], -g[::-1], m[::-1])
    for x, y in zip(u, v, strict=True):
        for k in x:
            if k != "output":
                np.testing.assert_allclose(x[k], y[k], atol=1e-12)
    for z in effects(a, b, g, a + g * b):
        np.testing.assert_allclose(z["information"], z["useful"], atol=1e-12)
        np.testing.assert_allclose(z["excess"], 0, atol=1e-12)
    for z in effects(a, b, g * 0, m):
        assert z["gate_component"] == z["interaction"] == 0
