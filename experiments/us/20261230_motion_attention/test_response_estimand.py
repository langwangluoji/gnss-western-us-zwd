"""Finite probability space for the population bias identity proposed in NEXT_STUDY.

This is a mathematical check only. It does not fit a regression or use GNSS data.
"""

import numpy as np


def test_conditional_response_and_quadratic_bias():
    # Context, possible additional report, output coordinate. The second
    # context has a negative useful response even when the first has a benefit.
    weights = np.array([[0.08, 0.22, 0.17], [0.13, 0.16, 0.24]])
    x = np.array(
        [[[2.0, 3.0], [4.0, 5.0], [8.0, 7.0]], [[2.0, 4.0], [3.0, 6.0], [0.0, 2.0]]]
    )
    f = np.array(
        [[[1.0, 3.0], [3.0, 5.0], [7.0, 7.0]], [[5.0, 1.0], [4.0, 0.0], [7.0, 3.0]]]
    )

    def mean(z):
        p = weights / weights.sum(1, keepdims=True)
        return (p[..., None] * z).sum(1, keepdims=True)

    def ip(u, v):
        return (weights * (u * v).mean(-1)).sum()

    def risk(y):
        return ip(x - y, x - y)

    def estimand(mu, nu):
        return 2 * ip(x - mu, f - nu) - ip(f - nu, f - nu)

    mx, mf = mean(x), mean(f)
    h = risk(mf) - risk(f)
    np.testing.assert_allclose(h, estimand(mx, mf), atol=1.0e-14)
    # Check the equivalent pair resampling expression by enumerating every
    # possible pair conditionally on each context.
    pair = weights[:, :, None] * weights[:, None, :] / weights.sum(1)[:, None, None]
    dx, df = [v[:, :, None, :] - v[:, None, :, :] for v in (x, f)]
    alt = (pair * (dx * df - 0.5 * df**2).mean(-1)).sum()
    np.testing.assert_allclose(h, alt, atol=1.0e-14)
    u = np.array([[[0.5, 0.3]], [[0.2, -0.6]]])
    for m, n in ((u, 0 * u), (0 * u, u), (u, u), (u, -u), (2 * u, 0.33 * u)):
        bias = estimand(mx + m, mf + n) - h
        np.testing.assert_allclose(bias, ip(m, m) - ip(m - n, m - n), atol=1.0e-13)
        assert (
            -2 * np.sqrt(ip(m, m) * ip(n, n)) - ip(n, n) - 1e-12
            <= bias
            <= ip(m, m) + 1e-12
        )

    # The paired score is invariant to arbitrary context-only intercepts
    # and to subtracting any context-only prediction of the added reports.
    def useful(y):
        return risk(mean(y)) - risk(y)

    v = np.array([[[0.4, 0.1]], [[-0.1, 0.35]]])
    k = np.array([[[1.1, -0.8]], [[0.7, 1.3]]])
    other = u + k * (f - mean(f) - v)
    np.testing.assert_allclose(useful(other), useful(k * f), atol=1e-13)
    np.testing.assert_allclose(useful(f + u), h, atol=1e-13)
    assert abs(risk(other) - risk(k * f)) > 1e-3
    d, t = f - other, 2 * x - f - other
    delta = h - useful(other)
    for a, b in ((0 * u, v), (u, 0 * v), (u, v), (u, -v)):
        proxy = ip(d - mean(d) - a, t - mean(t) - b)
        np.testing.assert_allclose(proxy - delta, ip(a, b), atol=1e-13)
        assert abs(proxy - delta) <= np.sqrt(ip(a, a) * ip(b, b)) + 1e-12
