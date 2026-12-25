import numpy as np
import pytest

from profile_projection import LIMITS, R0, column, project


def test_projection_global_optimum():
    rng = np.random.default_rng(547)
    data = rng.uniform(-100, 350, size=(800, 3))
    # Columns including negative values, both stationary points in the
    # domain and a small positive ground delay.
    data[:7] = [
        [0, 4, 7], [1, -0.8, 1.5], [0.01, -1, 300], [-1, 20, 100],
        [1, -1.3824, 2.01], [1, 1, 1], [1, -1000, -1000],
    ]
    opt = project(*data.T)
    assert opt.min() == LIMITS[0] and opt.max() == LIMITS[1]
    for r, (g, b, c) in zip(opt, data):
        if g <= 0:
            assert r == R0
            continue
        candidates = list(LIMITS)
        for t in np.roots([2 * g, 0, g - 2 * c, -b]):
            if abs(t.imag) < 1e-9 and LIMITS[0] < t.real < LIMITS[1]:
                candidates.append(t.real)

        def cost(x):
            return (g * x - b) ** 2 + (g * x * x - c) ** 2

        np.testing.assert_allclose(cost(r), min(map(cost, candidates)), atol=1e-9)


def test_contains_constrained_family():
    L = np.linspace(1, 4, 334)
    x = 125 * np.exp(-np.array([0, 0.1, 0.5, 1]) / L[:, None])
    ans, fixed, r = column(x)
    x[:, 1] = np.nan
    y, _, t = column(x)
    np.testing.assert_array_equal(ans, y)
    np.testing.assert_array_equal(r, t)
    np.testing.assert_allclose(-0.5 / np.log(t), L, atol=2e-13, rtol=0)
    np.testing.assert_allclose(y[:, 1], 125 * np.exp(-0.1 / L), atol=2e-13, rtol=0)
    np.testing.assert_allclose(fixed[:, 2], 125 * R0)
    x[50, 2] = np.nan
    with pytest.raises(ValueError):
        column(x)


def test_scalar_and_zero():
    y = np.array([[-8, 4, 2, 1], [0, 2, -6, 8]])
    assert not column(y)[0].any()
    assert np.isclose(project(91, 91 * R0, 91 * R0**2), R0)
