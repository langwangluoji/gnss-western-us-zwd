import numpy as np
import pytest
from scipy.optimize import minimize

from geometry import coordinates, restricted, simplex
from world import conditional, draw, layout, reports


@pytest.mark.parametrize("name", ("line", "narrow", "open", "cluster"))
def test_separate_routes(name):
    grid = layout(815, name, "block")
    sample = draw(grid, [705, 431], 16)
    p, a, b, m, linear, fp, fm, fl = conditional(grid, sample.obs)
    coord = coordinates(grid)
    z = coord.transform(reports(grid, sample.obs))
    sign, mean, gain, cubic = coord.response(z)
    np.testing.assert_allclose(p, 0.5 * (sign + 1), atol=1e-10)
    np.testing.assert_allclose(linear.reshape(mean.shape), mean, atol=1e-9)
    np.testing.assert_allclose((m - linear).reshape(mean.shape), gain, atol=1e-9)
    np.testing.assert_allclose(
        (a - b).reshape(mean.shape), 2 * z @ coord.f.T, atol=1e-8
    )
    total, approx, kl = coord.energies()
    np.testing.assert_allclose(
        total, (fl.var - 0.5 * (fp.var + fm.var)).ravel(), atol=1e-8
    )
    if name == "line":
        assert kl == 0
        assert total[:14].max() < 1e-14
        assert total[14:].mean() > 0
        assert np.max(np.abs(cubic)) == 0
    else:
        assert kl > 0 and approx.mean() > 0


def test_cubic_limit():
    rel = []
    for width in (0.001, 0.0005, 0.00025):
        grid = layout(802, "open", "block", width=width)
        sample = draw(grid, [651], 32)
        co = coordinates(grid)
        y = reports(grid, sample.obs)
        _, _, gain, cubic = co.response(co.transform(y))
        rel.append(np.linalg.norm(cubic - gain) / np.linalg.norm(gain))
    assert rel[2] < rel[1] < rel[0] < 0.1


def test_active_set_independent_reference():
    for s in range(6):
        r = np.random.default_rng(s)
        a = r.normal(size=(9, 9))
        c = a @ a.T + 0.01 * np.eye(9)
        b = r.normal(size=9)
        x, err = simplex(c, b)

        def f(w):
            return w @ c @ w - 2 * w @ b

        res = minimize(
            f,
            np.ones(9) / 9,
            method="SLSQP",
            bounds=[(0.0, None)] * 9,
            constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
            options={"ftol": 1e-12},
        )
        assert res.success and abs(f(x) - res.fun) < 1e-8 and err < 1e-8
    restricted(layout(808, "cluster", "spread"), -1)
