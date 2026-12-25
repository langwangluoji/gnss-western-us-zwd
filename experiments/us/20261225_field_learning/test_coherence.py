import numpy as np
from coherence import design, support, share, adjust, loss, objective
from field_law import dense, score_parts


def test_diagonal_and_restriction():
    rng = np.random.default_rng(618)
    h, n = 7, 9
    g = rng.normal(size=(20, 8))
    q = rng.normal(size=(n, 8))
    idx = np.array([5, 4, 1, 0])
    mask = rng.random((5, 20)) > 0.2
    x = support(g, q, mask)
    np.testing.assert_array_equal(x[:, idx], support(g, q[idx], mask))
    sd = np.exp(rng.normal(size=(5, n, h)))
    design_x = design(x, sd)
    b = np.linspace(0.5, 0.92, h)
    theta = rng.normal(size=(h, 4))
    frac = share(b, design_x, theta)
    prior = share(b, design_x, 0 * theta)
    np.testing.assert_allclose(prior, np.broadcast_to(b, frac.shape))
    U = rng.normal(size=(h, n, 12))
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    S = (U @ U.transpose(0, 2, 1)) * b[:, None, None] + np.eye(n) * (1 - b)[
        :, None, None
    ]
    adapted = adjust(S, frac[0].T, b)
    np.testing.assert_allclose(adjust(S, prior[0].T, b), S, atol=1e-12)
    np.testing.assert_allclose(np.diagonal(adapted, axis1=-2, axis2=-1), 1.0)
    assert np.linalg.eigvalsh(adapted).min() >= 0.01 - 1e-10
    np.testing.assert_allclose(
        adjust(S[:, idx][:, :, idx], frac[0, idx].T, b), adapted[:, idx][:, :, idx]
    )
    z = rng.normal(size=(n, h, h))
    L = np.linalg.cholesky(z @ z.transpose(0, 2, 1) + np.eye(h))
    D = dense(L, adapted).reshape(n, h, n, h)
    for i in range(n):
        np.testing.assert_allclose(D[i, :, i, :], L[i] @ L[i].T, atol=1e-11)
    e = rng.normal(size=(n, h))
    val = score_parts(e, 0 * e, sd[0], L, adapted)
    a = sd[0].ravel()
    full = D.reshape(len(a), len(a)) * a[:, None] * a[None, :]
    check = (
        np.linalg.slogdet(full)[1] + e.ravel() @ np.linalg.solve(full, e.ravel())
    ) / (2 * n * h) + 0.5 * np.log(2 * np.pi)
    np.testing.assert_allclose(val[0], check, atol=1.0e-9)


def test_gradient_and_objective():
    rng = np.random.default_rng(2026)
    b = 0.76
    n = 14
    z = rng.normal(size=(n, 1))
    X = rng.normal(size=(n, 1, 4))
    t = np.array([-0.2, 0.15, 1.2])
    S = b * np.exp(-abs(np.subtract.outer(np.arange(n), np.arange(n))) / 10) + (
        1 - b
    ) * np.eye(n)
    p = share(b, X[:, 0, [0, 2, 3]], t)
    val, grad = loss(S, z[:, 0], p, b)
    T = adjust(S, p, b)
    direct = (np.linalg.slogdet(T)[1] + (z.T @ np.linalg.solve(T, z)).item()) / (2 * n)
    np.testing.assert_allclose(val, direct, atol=1e-12)
    args = ([(S[None], [(X, z)])], b, 0, (0, 2, 3), 0)
    risk, d = objective(t, *args)
    np.testing.assert_allclose(risk, val, atol=1e-12)
    fd = np.array(
        [
            (objective(t + v, *args)[0] - objective(t - v, *args)[0]) / 2e-5
            for v in np.eye(3) * 1e-5
        ]
    )
    np.testing.assert_allclose(d, fd, atol=1e-9)
