"""Enumerate the entire conditional sign orbit for small nonlinear examples."""

from itertools import product
import numpy as np
from scipy.linalg import eigh
from scipy.stats import multivariate_normal

from scalar_bound import Context, Squares
from test_filter import inputs


def test_all_signs():
    cs, bs, ts = inputs()
    for n in (1, 2):
        model = Context(cs, bs, ts, n)
        rule = Squares(cs, model)
        y = np.array([0.74, 1.1]) * np.array(list(product([-1, 1], repeat=2)))
        c = y @ np.linalg.inv(rule.basis)
        p1, p2 = [multivariate_normal.pdf(c, cov=s) for s in cs]
        p = p1 / (p1 + p2)
        np.testing.assert_allclose(p, p[0], atol=1e-13)
        l1, l2 = [np.linalg.solve(s, b.T).T for s, b in zip(cs, bs, strict=True)]
        a, b = ts[0] - l1 @ bs[0].T, ts[1] - l2 @ bs[1].T
        d = c @ (l1 - l2).T
        avg = p[0] * a + (1 - p[0]) * b + p[0] * (1 - p[0]) * (d.T @ d) / len(d)
        _, e = eigh((a[n:, n:] - b[n:, n:]) / 2, (a[n:, n:] + b[n:, n:]) / 2)
        g, v, j = rule.moments(c)
        np.testing.assert_allclose(g, 2 * p - 1, atol=1e-13)
        for t in range(len(c)):
            np.testing.assert_allclose(v[t], e.T @ avg[n:, n:] @ e, atol=1e-13)
            np.testing.assert_allclose(j[t], e.T @ avg[n:, :n], atol=1e-13)
        loss = rule.improvement(c)
        assert np.min(loss) > 0
        assert np.min(model.improvement(c).mean(0) - loss.mean(0)) > 0
        flip = Squares(cs[::-1], Context(cs[::-1], bs[::-1], ts[::-1], n))
        np.testing.assert_allclose(flip.improvement(c), loss, atol=1e-12)


def test_equal_gaussian():
    args = [(x[0], x[0]) for x in inputs()]
    model = Context(*args, 1)
    rule = Squares(args[0], model)
    np.testing.assert_allclose(
        rule.improvement(np.array([[0.0, 1.0], [1.0, 2.0]])), 0.0, atol=1e-13
    )
