"""Certificate, solver, Gaussian density and blocked inference tests."""

import numpy as np
from resampling import Blocks
from test_lag import sample, dense
from lag_law import lag_basis, offdiag, moments as old_moments, scores as old_scores
from lag_fit import weights, COLUMNS
from spectral import (
    EPS,
    FITS,
    ADJ,
    MODEL,
    derivatives,
    objective,
    solve,
    layout,
    lift,
    certificate,
    parameters,
    spectral_matrix,
    basis,
    moments,
    covariance,
)
from spectral_scores import score, aggregate_weights, records, intervals, METRICS


def fits_example(rng):
    result = {}
    for name in FITS:
        rows, d = layout(name)
        U = rng.normal(size=(21, d, d))
        H = U.transpose(0, 2, 1) @ U + 0.15 * np.eye(d)
        b = rng.normal(size=(21, d))
        x, report = solve(H, b, name)
        assert report["gap"] < 5e-7 and report["objective"] < 0
        assert np.linalg.eigvalsh(certificate(lift(x, name)))[0] >= EPS - 1e-10
        result[name] = x
    return result


def test_barrier_gradient_curvature_and_unconstrained_case():
    rng = np.random.default_rng(653)
    for model in FITS:
        deriv = derivatives(model)
        dim = len(deriv)
        x = rng.normal(scale=0.04, size=dim)
        M = np.eye(dim)
        b = rng.normal(size=dim)
        val, grad, gap, hess = objective(x, M, b, deriv, 0.17)
        step = 1.0e-6
        num = []
        rows = []
        for s in step * np.eye(dim):
            p, g, _ = objective(x + s, M, b, deriv, 0.17, order=1)
            n, t, _ = objective(x - s, M, b, deriv, 0.17, order=1)
            num.append((p - n) / (2 * step))
            rows.append((g - t) / (2 * step))
        np.testing.assert_allclose(grad, num, atol=2e-8, rtol=1e-7)
        np.testing.assert_allclose(hess, rows, atol=2e-8, rtol=1e-7)
        assert np.linalg.eigvalsh(hess).min() > 0 and gap > 0
        _, d = layout(model)
        H = np.tile(np.eye(d), (21, 1, 1))
        z, report = solve(H, np.zeros((21, d)), model)
        np.testing.assert_array_equal(z, 0)
        assert report["gap"] < 5e-7
        np.testing.assert_allclose(
            certificate(lift(x, model)) - np.eye(21),
            np.einsum("i,ijk->jk", x, deriv),
            atol=1e-13,
        )


def test_spectra_and_random_restriction():
    rng, _, q, S, _, par = sample()
    fits = fits_example(rng)
    A = basis(q, weights())
    subset = rng.permutation(len(q))[:6]
    restricted = basis(q[subset], weights())
    take = np.concatenate([j * len(q) + subset for j in range(7)])
    for name in ("full", "even", "adjacent", "state", "reverse", "shuffled"):
        u = np.array([0.6, 0.8])
        x = parameters(name, fits, par["full"], u, -u)
        cert = certificate(x)
        assert np.linalg.eigvalsh(cert)[0] >= EPS - 1e-9
        for scale in [0, 1e-6, 0.05, 0.5, 1, 2, 10, 1e5]:
            for phi in np.linspace(0, 2 * np.pi, 11):
                t = np.array([np.sin(phi), np.cos(phi)]) * scale
                D = np.vstack([np.eye(7), 1j * t[0] * np.eye(7), 1j * t[1] * np.eye(7)])
                expected = D.conj().T @ cert @ D / (1 + np.sum(t**2))
                np.testing.assert_allclose(spectral_matrix(x, t), expected, atol=1e-11)
                assert np.linalg.eigvalsh(expected)[0] >= EPS - 1e-9
        C = covariance(S, A, x)
        assert np.linalg.eigvalsh(C)[0] >= 0.01 - 1e-9
        crop = covariance(S[:, subset][:, :, subset], restricted, x)
        np.testing.assert_allclose(crop, C[np.ix_(take, take)], atol=1e-11)
        for j in range(len(q)):
            np.testing.assert_array_equal(C[j :: len(q), j :: len(q)], np.eye(7))
        for j in range(7):
            np.testing.assert_array_equal(
                C.reshape(7, len(q), 7, len(q))[j, :, j, :], S[j]
            )


def test_reproduces_adjacent_blocks_and_scores():
    rng, _, q, S, small, earlier = sample()
    A = basis(q, weights())
    np.testing.assert_allclose(A[ADJ], lag_basis(q, weights()), atol=1e-11)
    u = np.zeros(2)
    x = parameters("ball", {}, earlier["full"], u)
    C = covariance(S, A, x)
    baseline = dense(S, offdiag(small, "full", u, earlier))
    np.testing.assert_allclose(C, baseline, atol=1e-12)
    z = rng.normal(size=(7, len(q), 2))
    vol = rng.normal(size=(7, 2))
    h, b = moments(S, A, z)
    h0, b0 = old_moments(S, small, z)
    np.testing.assert_allclose(h[ADJ], h0, atol=1e-11)
    np.testing.assert_allclose(b[ADJ], b0, atol=1e-11)
    ref = old_scores(S, small, z, vol, u, earlier)
    np.testing.assert_allclose(score(C, z, vol), ref[3], atol=1e-11)


def test_station_average_variance_by_explicit_time_mixing():
    rng, _, q, S, _, _ = sample(9)
    x = rng.normal(size=(21, 3)) * 0.03
    n = len(q)
    C = covariance(S, basis(q, weights()), x)
    L = np.tril(rng.normal(size=(n, 7, 7)))
    sd = np.exp(rng.normal(size=(n, 7)))
    weights0 = aggregate_weights(L, sd)
    T = np.zeros_like(C)
    for i in range(n):
        T[i::n, i::n] = np.diag(sd[i]) @ L[i]
    means = np.zeros_like(weights0)
    means[-n:, 0] = 1 / n
    means[n:, 1] = 1 / (6 * n)
    np.testing.assert_allclose(T.T @ means, weights0, atol=1e-12)
    response = score(
        C.copy(),
        rng.normal(size=(7, n, 2)),
        np.zeros((7, 2)),
        np.stack([weights0] * 2, -1),
        np.zeros((2, 2)),
    )
    expected = np.diag(means.T @ T @ C @ T.T @ means)
    np.testing.assert_allclose(response[0, [11, 16]], expected, atol=1e-11)
    assert response.shape == (2, len(METRICS))


def test_end_to_end_gaps():
    rng, g, q, _, _, prev = sample(13)
    fits = {
        k: rng.normal(scale=0.02, size=(len(layout(k)[0]), layout(k)[1])) for k in FITS
    }
    ts = 6 + np.arange(160) * 48
    y = rng.normal(size=(len(ts), len(q), 7))
    y[rng.random(y.shape) < 0.03] = np.nan
    y[:65, 1] = np.nan
    y[:3, :8, 0] = np.nan
    z = rng.normal(size=(ts[-1] + 1, len(g)))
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
    u = rng.normal(size=(len(y), 2))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    raw, good = records(
        sample_data, y, fc, fits, prev["full"], u, np.roll(np.arange(len(u)), 5)
    )
    valid = np.isfinite(y)
    use = valid.all(2) & (valid.sum(0) >= 120).all(1)
    np.testing.assert_array_equal(good, use.sum(1) >= 8)
    df, seed = intervals(Blocks(ts, q, draws=128), raw, good)
    assert df.issues.eq(good.sum()).all() and df.sim_lo.notna().sum() == 5
    for label in MODEL:
        a = df[df.name == label].set_index("metric").estimate.loc[METRICS]
        b = seed[seed.name == label][METRICS].mean(0)
        np.testing.assert_allclose(a, b, atol=1e-11)
    assert len(COLUMNS) == 10
