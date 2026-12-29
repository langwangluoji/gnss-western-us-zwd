"""Compare deterministic posterior energies to direct low-dimensional integration."""

import numpy as np
from scipy.special import roots_hermitenorm, expit
from posterior_integral import energies, hidden_weights
from cubic import average_law


def direct(cs, bs):
    t, w = roots_hermitenorm(128)
    points = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
    weight = np.outer(w, w).ravel() / (2 * np.pi)
    coefs = [np.linalg.solve(c, b.T) for c, b in zip(cs, bs, strict=True)]
    linear = np.linalg.solve(sum(cs), sum(bs).T)
    g = u = 0.0
    for c in cs:
        y = points @ np.linalg.cholesky(c).T
        logs = [
            -0.5
            * (
                np.linalg.slogdet(cc)[1]
                + np.sum(y * np.linalg.solve(cc, y.T).T, axis=1)
            )
            for cc in cs
        ]
        p = expit(logs[0] - logs[1])
        a, b = [y @ r for r in coefs]
        m = b + p[:, None] * (a - b)
        g += weight @ np.mean((m - y @ linear) ** 2, axis=1) / 2
        u += (weight * p * (1 - p)) @ np.mean((a - b) ** 2, axis=1) / 2
    return g, u


def test_distinct_log_determinants_and_mixed_signs():
    cs = [np.array([[1.1, 0.18], [0.18, 0.8]]), np.array([[0.9, -0.13], [-0.13, 1.2]])]
    bs = [
        np.array([[0.1, 0.22], [-0.05, 0.23]]),
        np.array([[0.2, -0.06], [0.02, -0.15]]),
    ]
    for pair in (cs, cs[::-1], cs[:1] * 2):
        g, u = direct(pair, bs)
        z, w, _ = energies(pair, bs)
        energy = (z * z).mean(0)
        np.testing.assert_allclose([energy @ (1 - w), energy @ w], [g, u], atol=2e-12)
        _, _, known = average_law(pair, bs)
        np.testing.assert_allclose(known, energy.sum(), atol=2e-12)


def test_zero_residual_and_identity():
    a = np.array([[0.3, 0.4]])
    cs = [np.eye(2), np.array([[0.8, 0.1], [0.1, 1.1]])]
    z, _, _ = energies(cs, [a @ c for c in cs])
    np.testing.assert_allclose(z, 0, atol=1e-12)
    np.testing.assert_allclose(hidden_weights(np.zeros(4), 56), 1)
