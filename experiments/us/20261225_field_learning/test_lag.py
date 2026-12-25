"""Independent small-dimensional and end-to-end checks of lag dependence."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from lag_law import (
    FITS,
    MODELS,
    RADIUS,
    RIDGE,
    direction,
    projection,
    lag_basis,
    offdiag,
    parts,
    moments,
    fit_ball,
    scores,
)
from likelihood import atoms, matrices
from lag_fit import weights, COLUMNS
from lag_scores import records, intervals
from resampling import Blocks


def sample(n=12):
    rng = np.random.default_rng(62253)
    g, q = rng.uniform(-0.15, 0.15, (2, n, 8))
    q[-1] = q[0]
    D = atoms(matrices(g, q), np.arange(n) % 2 == 0)
    w = weights()
    S = (w @ D.reshape(8, -1)).reshape(7, n, n)
    S[:, np.arange(n), np.arange(n)] = 1.0
    params = {}
    for name in FITS:
        x = rng.normal(size=(6, projection(name, np.zeros(2)).shape[1]))
        params[name] = RADIUS * x / np.linalg.norm(x, axis=1, keepdims=True)
    return rng, g, q, S, lag_basis(q, w), params


def dense(S, B):
    M = block_diag(*S)
    n = len(S[0])
    if B is not None:
        for i, a in enumerate(B):
            left, right = slice(i * n, (i + 1) * n), slice((i + 1) * n, (i + 2) * n)
            M[left, right] = a
            M[right, left] = a.T
    return M


def test_direction_units_and_order():
    rng, g, _, _, _, _ = sample()
    g[:, 2] *= 10
    z = rng.normal(size=(10, len(g)))
    z[0, 1] = np.nan
    z[7] = np.nan
    u, support = direction(g, [6, 7], z)
    assert tuple(support) == (len(g) - 1, 0)
    d = np.zeros(2)
    for i in range(len(g)):
        for j in range(i):
            if 1 in (i, j):
                continue
            step = (g[i, :2] - g[j, :2]) * 1000
            r = np.linalg.norm(step)
            delta = np.diff(z[[0, 3, 6]][:, [j, i]], axis=0)
            delta *= np.exp(np.clip(3 * g[[j, i], 2] / 2.2, -1, 1))
            d += np.exp(-r / 100) * np.linalg.det(delta) * step / (10 + r)
    np.testing.assert_allclose(u[0], d / np.linalg.norm(d), atol=1e-12)
    np.testing.assert_equal(u[1], 0)
    p = rng.permutation(len(g))
    np.testing.assert_allclose(direction(g[p], [6], z[:, p])[0][0], u[0], atol=1e-12)
    np.testing.assert_allclose(direction(g, [6], z[:7][::-1])[0][0], -u[0], atol=1e-12)
    z[7:] = 1e8
    np.testing.assert_allclose(direction(g, [6], z)[0][0], u[0], atol=1e-12)
    z[:] = np.arange(10)[:, None]
    np.testing.assert_equal(direction(g, [6], z)[0], 0)
    with pytest.raises(ValueError):
        direction(g, [5], z)


def test_spectrum_and_marginals():
    rng, _, q, S, A, params = sample()
    radius = np.geomspace(1e-6, 1e6, 1200)
    radial = (2 - radius**2) / (2 * (1 + radius**2))
    odd = 2 * radius / (1 + radius**2)
    theta = params["full"]
    cross = (
        theta[:, 0, None] * radial
        + 1j * np.linalg.norm(theta[:, 1:], axis=1)[:, None] * odd
    )
    assert np.max(np.abs(cross)) <= RADIUS + 1e-12
    np.testing.assert_allclose(A[:, 0], A[:, 0].transpose(0, 2, 1))
    np.testing.assert_allclose(A[:, 1:], -A[:, 1:].transpose(0, 1, 3, 2))
    take = np.array([9, 0, 5, 2, 3])
    sub = lag_basis(q[take], weights())
    np.testing.assert_allclose(sub, A[:, :, take][:, :, :, take])
    n = len(q)
    u = np.array([0.6, -0.8])
    temporal = np.tril(rng.normal(size=(n, 7, 7)))
    temporal[:, np.arange(7), np.arange(7)] = 1
    for name in MODELS:
        b = offdiag(A, name, u, params)
        M = dense(S, b)
        assert np.linalg.eigvalsh(M).min() > 0.009999
        for i in range(n):
            local = M[i::n, i::n]
            np.testing.assert_array_equal(local, np.eye(7))
            t = temporal[i]
            np.testing.assert_allclose(t @ local @ t.T, t @ t.T)
    np.testing.assert_allclose(
        offdiag(A, "state", u, params).transpose(0, 2, 1),
        offdiag(A, "reverse", u, params),
    )
    params["full"] *= 1.001
    with pytest.raises(ValueError):
        offdiag(A, "full", u, params)


def test_dense_likelihood():
    rng, _, q, S, A, params = sample(10)
    z = rng.normal(size=(7, len(q), 2))
    u = np.array([1.0, 0.0])
    vol = rng.normal(size=(7, 2))
    result = scores(S, A, z, vol, u, params)
    for i, name in enumerate(MODELS):
        B = offdiag(A, name, u, params)
        c, qv = parts(S, B, z)
        M = dense(S, B)
        W = np.linalg.cholesky(M)
        v = np.linalg.solve(W, z.reshape(len(M), 2)).reshape(z.shape)
        np.testing.assert_allclose(qv, (v * v).mean(1), atol=1e-11)
        np.testing.assert_allclose(
            c[:, 0], np.log(W.diagonal()).reshape(7, -1).mean(1), atol=1e-11
        )
        expected = vol.mean(0) + 0.5 * (
            np.log(2 * np.pi) + np.linalg.slogdet(M)[1] / len(M) + (v * v).mean((0, 1))
        )
        np.testing.assert_allclose(result[i, :, 0], expected, atol=1e-12)
        # Reconstruct the score independently after scaling and time mixing.
        W0 = np.zeros_like(M)
        for j in range(len(q)):
            T = np.tril(rng.normal(scale=0.3, size=(7, 7)), k=-1) + np.diag(
                np.exp(vol[:, 0])
            )
            W0[j :: len(q), j :: len(q)] = T
        Sigma = W0 @ M @ W0.T
        e = W0 @ z[..., 0].ravel()
        direct = 0.5 * (
            np.log(2 * np.pi)
            + (np.linalg.slogdet(Sigma)[1] + e @ np.linalg.solve(Sigma, e)) / len(M)
        )
        np.testing.assert_allclose(result[i, 0, 0], direct, atol=1e-10)


def test_normal_system_and_active_constraint():
    rng, _, q, S, A, params = sample()
    z = rng.normal(size=(7, len(q), 2))
    H, b = moments(S, A, z)
    L = np.linalg.cholesky(S)
    i = 2
    x = params["full"][i]

    def loss(theta):
        B = np.einsum("a,aij->ij", theta, A[i])
        val = 0.0
        for j in range(2):
            e = B - np.outer(z[i, :, j], z[i + 1, :, j])
            t = np.linalg.solve(L[i], e)
            val += np.square(np.linalg.solve(L[i + 1], t.T)).sum() / (2 * len(q))
        return val + RIDGE * theta @ theta

    direct = np.array([(loss(x + p) - loss(x - p)) / 2e-5 for p in np.eye(3) * 1e-5])
    np.testing.assert_allclose(direct, 2 * (H[i] @ x - b[i] + RIDGE * x), atol=2e-8)
    for name in FITS:
        P = projection(name, [1.0, 0.0])
        sol, dual, gap, delta = fit_ball(P.T @ H[i] @ P, P.T @ b[i])
        np.testing.assert_allclose(loss(P @ sol) - loss(np.zeros(3)), delta, atol=1e-10)
        assert dual >= 0 and gap < 1e-10 and delta <= 0
    x, d, g, _ = fit_ball(np.eye(2), np.array([3.0, 4.0]))
    np.testing.assert_allclose(x, RADIUS * np.array([0.6, 0.8]))
    assert d > 0 and g < 1.0e-11
    x, d, _, _ = fit_ball(np.eye(2), np.array([0.0, 0.01]))
    assert d == 0 and np.linalg.norm(x) < RADIUS


def test_scoring_pipeline_with_incomplete_synthetic_data():
    rng, g, q, _, _, params = sample(14)
    ts = 6 + np.arange(164) * 24
    y = rng.normal(size=(len(ts), len(q), 7))
    y[rng.random(y.shape) < 0.03] = np.nan
    y[:60, 1] = np.nan
    y[:4, :10, 0] = np.nan
    z = rng.normal(size=(ts[-1] + 1, len(g)))
    u, _ = direction(g, ts, z)
    sample_data = dict(g=g, q=q, z=z, ts=ts, start=0)
    fc = [
        (
            rng.normal(size=y.shape),
            np.ones_like(y),
            rng.normal(scale=0.09, size=(*y.shape, 2)),
            np.full_like(y, 0.25),
        )
        for _ in range(2)
    ]
    raw, good = records(sample_data, y, params, u, fc)
    valid = np.isfinite(y)
    use = valid.all(2) & (valid.sum(0) >= 120).all(1)
    np.testing.assert_array_equal(good, use.sum(1) >= 8)
    summary, seed = intervals(Blocks(ts, q, draws=128), raw, good)
    assert (summary["issues"] == good.sum()).all() and len(seed) == 12
    assert summary.sim_lo.notna().sum() == 4
    for k in COLUMNS:
        for name in MODELS:
            est = summary[
                (summary.metric == k) & (summary.name == name)
            ].estimate.item()
            np.testing.assert_allclose(est, seed[seed.name == name][k].mean())
