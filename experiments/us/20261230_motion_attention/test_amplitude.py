"""Compare the rank bound with direct regression, SVD and a directional grid."""

import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import multivariate_normal

from affine_ceiling import Context
from amplitude_bound import design, integrate, lower, optimal
from test_filter import inputs


def test_rank_one_and_orthogonal():
    a = np.array([[[3.0, 0.0]]])
    b = np.array([[[0.0, 2.0]]])
    d = np.ones((1, 2))
    np.testing.assert_allclose(lower(a, b, d), 2.0)
    np.testing.assert_allclose(lower(a, -2 * a, d), 0.0)
    np.testing.assert_allclose(lower(a, a * 0, d), 0.0)
    np.testing.assert_allclose(lower(a[..., :1], a[..., :1] / 3, d[:, :1]), 0.0)
    rng = np.random.default_rng(1125)
    a, b = rng.normal(size=(2, 17, 5, 9))
    d = rng.uniform(0.02, 1, (17, 9))
    rows = np.stack((a, b), axis=2) * np.sqrt(d)[:, None, None, :]
    sv = np.linalg.svd(rows, compute_uv=False)
    np.testing.assert_allclose(lower(a, b, d), sv[..., 1] ** 2 / 2, atol=2e-14)
    np.testing.assert_allclose(lower(a, b, d), lower(b, a, d))


def test_direct_solve_and_amplitude_grid():
    cs, bs, ts = inputs()
    model = Context(cs, bs, ts, 1)
    u, w = roots_hermitenorm(48)
    y = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    weights = np.outer(w, w).ravel() / (2 * np.pi)
    estimate = integrate(model, y)[:, :, 0]
    # Form the full joint conditional distribution in original report coordinates.
    f = [np.linalg.solve(c, b.T).T for c, b in zip(cs, bs, strict=True)]
    r1, r2 = [t - s @ b.T for t, s, b in zip(ts, f, bs, strict=True)]
    phi = np.arange(720) * np.pi / 720
    fixed = np.stack([np.cos(phi), np.sin(phi)], 1)
    losses = []
    best = []
    for root in model.chol:
        c = y @ root.T
        density = np.stack([multivariate_normal.pdf(c, cov=v) for v in cs])
        p = density[0] / density.sum(0)
        gap = c @ (f[0] - f[1]).T
        b = p[:, None, None]
        joint = b * r1 + (1 - b) * r2 + b * (1 - b) * gap[:, :, None] * gap[:, None, :]
        v = joint[:, 1:, 1:]
        cov = joint[:, 1:, :1]
        slope = np.linalg.solve(v, cov)
        value = (slope * cov).sum((1, 2))
        k, d, penalty = optimal(model, c)
        g = 2 * p[:, None] - 1
        z = c @ model.dz
        full = (
            np.eye(2) * d[:, None, :]
            + (1 - g * g)[:, :, None] * z[:, None, :] * z[:, :, None]
        )
        np.testing.assert_allclose(((k @ full) * k).sum((1, 2)), value, atol=2e-12)
        np.testing.assert_allclose(
            (k @ full)[:, 0, :],
            model.p0 + g * model.p1 + (1 - g * g) * (c @ model.dx) * z,
            atol=2e-12,
        )
        np.testing.assert_allclose(penalty, model.improvement(c), atol=2e-12)
        best.append(value)
        # Optimize a(C) separately at every context for every candidate direction.
        amp = (cov[:, :, 0] @ fixed.T) ** 2 / np.einsum(
            "ni,bij,nj->bn", fixed, v, fixed
        )
        losses.append(value[:, None] - amp)
    loss = (losses[0] + losses[1]) / 2
    assert np.min(loss - estimate[:, :1]) > -2.0e-12
    assert (weights @ loss).min() >= weights @ estimate[:, 0] - 2.0e-12
    np.testing.assert_allclose(
        weights @ estimate[:, 1],
        weights @ np.mean(best, axis=0) - model.gated[0, 0],
        atol=1.0e-10,
    )


def test_degenerate_cases():
    cs, bs, ts = inputs()
    y = np.array([[0.0, 0.0], [1.0, -2.0], [1.0, 0.0]])
    model = Context(*[(s[0], s[0]) for s in (cs, bs, ts)], 1)
    np.testing.assert_allclose(integrate(model, y), 0.0, atol=1.0e-13)
    single = Context(cs, bs, ts, 2)
    np.testing.assert_allclose(integrate(single, y)[:, 0], 0.0, atol=1.0e-13)
    for r in design(208, "line", "spread"):
        assert r["margin"] == 0.0 and r["loss_lower"] == 0.0


def test_equal_variance_swap():
    """Algebraic check for the proposed frozen intervention. No trained estimator."""

    def swap(k, other, v):
        base = k @ v @ k
        donor = other @ v @ other
        if donor == 0:
            return k.copy()
        sign = -1 if k @ v @ other < 0 else 1
        return sign * np.sqrt(base / donor) * other

    rng = np.random.default_rng(47477)
    x = rng.standard_normal((5, 5))
    v = x @ x.T + np.eye(5)
    k, other, p = rng.standard_normal((3, 5))
    for scale in (-2, 0, 0.2, 3):
        np.testing.assert_allclose(swap(k, scale * k, v), k)
    np.testing.assert_array_equal(swap(k * 0, other, v), 0)
    w = swap(k, other, v)
    np.testing.assert_allclose(w @ v @ w, k @ v @ k)

    def h(a):
        return 2 * a @ p - a @ v @ a

    np.testing.assert_allclose(h(k) - h(w), 2 * (k - w) @ p)
    # For the conditionally optimal direction the gap is strictly positive.
    p = v @ k
    assert h(k) - h(w) > 0


def test_swapped_response_conditions_on_donor():
    """Unpaired donors can create an apparent benefit even with equal signal."""
    # Given the current history, U, W and the donor choice are independent.
    u, w = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float).T
    x = u + w
    z = np.stack([1 + u, -1 + w])
    np.testing.assert_array_equal(np.cov(z, bias=True), np.eye(2))
    np.testing.assert_array_equal((z * x).mean(axis=1), np.ones(2))

    def risk(pred):
        return np.mean((x - pred) ** 2)

    for r in (np.zeros((2, 1)), np.array([[1], [-1]]), np.array([[2], [3]])):
        # Original row e1. The equal-variance swap uses e1 or e2.
        swapped = z - r
        original = swapped[0]
        by_donor = swapped.mean(axis=1, keepdims=True)
        h = risk(original.mean()) - risk(original)
        fixed = risk(by_donor) - risk(swapped)
        redrawn = risk(swapped.mean()) - risk(swapped)
        np.testing.assert_allclose(h, 1)
        np.testing.assert_allclose(fixed, h)
        np.testing.assert_allclose(fixed - redrawn, np.var(by_donor))
        if not r.any():
            np.testing.assert_allclose(redrawn, 0)
        if not by_donor.any():
            np.testing.assert_allclose(redrawn, fixed)
