"""An independent check of the conditional projection and its outer integral."""

import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import multivariate_normal

from affine_ceiling import Context, scalar_optimum, design
from test_filter import inputs, direct


def truth(cs, bs, ts, y, n):
    # Evaluate the full conditional covariance, without the change of basis.
    weights = np.stack([multivariate_normal.pdf(y, cov=c) for c in cs], axis=-1)
    p = weights[:, 0] / weights.sum(1)
    f = [np.linalg.solve(c, b.T).T for b, c in zip(bs, cs, strict=True)]
    a, b = [t - k @ v.T for t, k, v in zip(ts, f, bs, strict=True)]
    gap = y @ (f[0] - f[1]).T
    q = p[:, None, None]
    h = q * a + (1 - q) * b + q * (1 - q) * gap[:, :, None] * gap[:, None, :]
    m = direct(cs, bs, ts)
    w0, w1, gain = scalar_optimum(m, n)
    cov = h[:, n:, n:]
    cross = h[:, n:, :n]
    k = np.linalg.solve(cov, cross).transpose(0, 2, 1)
    err = k - w0 - (2 * q - 1) * w1
    losses = ((err @ cov) * err).sum(-1)
    best = (k * cross.transpose(0, 2, 1)).sum(-1)
    return losses, best, gain


def test_conditional_at_each_context_and_integral():
    cs, bs, ts = inputs()
    u, w = roots_hermitenorm(56)
    z = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    y = np.vstack([z @ np.linalg.cholesky(c).T for c in cs])
    weights = np.tile(np.outer(w, w).ravel(), 2) / (4 * np.pi)
    for n in (1, 2):
        model = Context(cs, bs, ts, n)
        losses, best, gain = truth(cs, bs, ts, y, n)
        diff = model.improvement(y)
        np.testing.assert_allclose(diff, losses, atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(gain, model.gated, atol=1e-11)
        np.testing.assert_allclose(
            weights @ diff, weights @ best - gain.diagonal(), atol=1e-10
        )
        flip = Context(cs[::-1], bs[::-1], ts[::-1], n)
        np.testing.assert_allclose(flip.improvement(y), diff, atol=1e-11, rtol=1e-10)
        assert np.min(weights @ diff) > 0


def test_joint_gaussian_and_line():
    args = [(p[0], p[0]) for p in inputs()]
    model = Context(*args, 1)
    np.testing.assert_allclose(
        model.improvement(np.array([[0.0, 0.0], [3.0, 2.0]])), 0.0, atol=1e-13
    )
    for row in design(211, "line", "block"):
        assert row["extra_context"] == 0 and abs(row["nonlinear"]) < 1e-10
