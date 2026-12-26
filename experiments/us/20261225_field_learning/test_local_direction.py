"""Checks for local projections of the spectral kernels, no receiver data."""

import numpy as np
import pytest
from lag_law import RADII
from dependence import kernel
import spectral as base
import local_direction as loc


def example(n=11, seed=31008):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 8)) * 0.15
    q[2] = q[1]
    u = np.array([0.6, -0.8])
    v = rng.normal(size=(n, 2)) * 10
    v[0] = 0
    v[1] *= 1e-12
    w = rng.uniform(0.02, 0.16, (7, 8))
    w[:, [4, 5]] = 0.0
    opt = rng.normal(size=(21, 2))
    bottom = np.linalg.eigvalsh(base.certificate(base.lift(opt, "state")))[0]
    opt *= 0.989 / (1 - bottom)
    S = (1 - w.sum(1))[:, None, None] * np.eye(n)
    for j, r in RADII.items():
        S += w[:, j, None, None] * kernel(q, q, r, 2.5 if j == 3 else None)
    S += w[:, 7, None, None]
    return q, u, loc.feature(v), w, opt, S


def test_projected_spectrum():
    rng = np.random.default_rng(211)
    x = example()[4]
    margin = np.linalg.eigvalsh(base.certificate(base.lift(x, "state")))[0]
    assert margin >= 0.01
    for p in [0.0, 1e-10, 0.15, 1, 4, 130, 1e9]:
        t = rng.normal(size=2)
        t *= p / np.linalg.norm(t)
        M = loc.spectrum(x, t)
        np.testing.assert_allclose(M.conj().T, M)
        spectrum = np.linalg.eigvalsh(M)
        assert spectrum[0] >= margin - 1e-11
        # Orthogonally change the channel basis. Two of the four channels
        # carry radial dependence alone. The other two point in opposite directions.
        ref = base.lift(x, "state")
        expected = np.sort(
            np.concatenate(
                [
                    np.linalg.eigvalsh(base.spectral_matrix(ref, y))
                    for y in [[p, 0], [-p, 0], [0, p], [0, p]]
                ]
            )
        )
        np.testing.assert_allclose(spectrum, expected, atol=2e-11)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(loc.mixing(t)), [-p, 0, 0, p], atol=1e-6
        )


def test_uniform_limit_recovers_regional_and_zero():
    q, u, b, w, x, S = example()
    for g in (u, np.zeros(2), u * 0.27):
        bank = loc.local_blocks(
            S, loc.components(q, w), g, np.broadcast_to(loc.common(g), b.shape)
        )
        C = bank.matrix(x)
        expected = base.covariance(S, base.basis(q, w), base.lift(x, "state", g))
        np.testing.assert_allclose(C, expected, atol=2e-14)


def test_direct_four_channel_formula_and_sign():
    q, u, b, w, x, S = example(6)
    n = len(q)
    theta = loc.local_blocks(S, loc.components(q, w), u, b)
    xbar = base.lift(x, "state")
    A, G, _ = base.matrices(xbar)
    region = loc.common(u)
    for sign in (-1, 0, 1):
        true = (1 - w.sum(1))[:, None, None] * np.eye(n)
        true += w[:, 7, None, None]
        B = np.zeros((7, n, 7, n))
        B[np.arange(7), :, np.arange(7), :] = true
        for j, ell in RADII.items():
            K = kernel(q, q, ell, 2.5 if j == 3 else None)
            loc_s = 1 if j == loc.BROAD else sign
            sites = np.tile(b, (7, 1, 1))
            if j == loc.BROAD:
                sites[:] = region
            sites[0] = region
            mat = loc.channels(sites)
            for i, k in np.ndindex(n, n):
                vec = (q[k, :2] - q[i, :2]) * 1000 / ell
                r = np.linalg.norm(vec)
                gram = mat[:, i] @ mat[:, k].T
                odd = mat[:, i] @ loc.mixing(vec) @ mat[:, k].T
                C = (np.eye(7) + A * r / 2) * gram + loc_s * (2 / 3) * G * odd
                B[:, i, :, k] += K[i, k] * C * np.sqrt(np.outer(w[:, j], w[:, j]))
        np.testing.assert_allclose(
            B.reshape(7 * n, 7 * n), theta.matrix(x, sign), atol=3e-15
        )
        np.testing.assert_allclose(B[0, :, 0, :], S[0], atol=1e-14)


def test_restriction_and_marginals():
    q, u, b, w, x, S = example(13, 420)
    n = len(q)
    A = loc.local_blocks(S, loc.components(q, w), u, b)
    index = np.array([7, 0, 1, 2, 11])
    B = loc.local_blocks(
        S[:, index][:, :, index], loc.components(q[index], w), u, b[index]
    )
    linear = np.concatenate([index + n * j for j in range(7)])
    for sign in (-1, 0, 1):
        M = A.matrix(x, sign)
        np.testing.assert_allclose(
            B.matrix(x, sign), M[np.ix_(linear, linear)], atol=2e-15
        )
        np.testing.assert_allclose(M, M.T, atol=1e-13)
        assert np.linalg.eigvalsh(M)[0] >= np.min(1 - w.sum(1)) - 1e-12
        for z in range(n):
            np.testing.assert_allclose(M[z::n, z::n], np.eye(7), atol=2e-14)
        np.testing.assert_array_equal(M[:n, :n], S[0])
    np.testing.assert_allclose(
        A.matrix(x, 0), (A.matrix(x, 1) + A.matrix(x, -1)) / 2, atol=2e-15
    )


def test_quadratic_loss():
    q, u, b, w, x, S = example()
    B = loc.local_blocks(S, loc.components(q, w), u, b)
    z = np.random.default_rng(81).normal(size=(7, len(b)))
    H, v = loc.moments(B, z)
    assert np.linalg.eigvalsh(H).min() >= -1e-12
    C = B.matrix(x).reshape(7, len(q), 7, len(q))
    total = np.einsum("pi,pij,pj->p", x, H, x) - 2 * (v * x).sum(axis=1)
    for p, (i, j) in enumerate(base.PAIR):
        Ti = np.linalg.inv(np.linalg.cholesky(B.spatial[i]))
        Tj = np.linalg.inv(np.linalg.cholesky(B.spatial[j]))
        pred = Ti @ C[i, :, j, :] @ Tj.T
        truth = np.outer(Ti @ z[i], Tj @ z[j])
        value = ((pred - truth) ** 2 - truth**2).sum() / len(q)
        np.testing.assert_allclose(total[p], value, atol=2e-12)


def test_invalid_states():
    q, u, b, w, x, S = example()
    g = loc.components(q, w)
    with pytest.raises(ValueError):
        loc.local_blocks(S, g, u, 2 * b)
    with pytest.raises(ValueError):
        loc.common([1.0, 1.0])
    with pytest.raises(ValueError):
        loc.feature([[np.nan, 1]])
    with pytest.raises(ValueError):
        loc.components(q, w - 1)
    with pytest.raises(ValueError):
        loc.local_blocks(S, g, u, b).matrix(x, 2)
