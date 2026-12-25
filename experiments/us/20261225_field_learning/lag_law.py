"""Constrained adjacent-time blocks for spatially correlated innovations.

All arrays here are in time-major order. S[k] is an n x n innovation
correlation, B[k] is the Cov(earlier row i, later column j) block.
No directional term represents measured atmospheric transport.
"""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from dependence import kernel

RADII = {0: 30, 1: 75, 2: 150, 3: 75, 6: 1500}
RADIUS = 0.49
RIDGE = 1.0e-6
FITS = ("even", "odd", "full", "state")
MODELS = ("parent", *FITS, "reverse")
FAMILY = ("full-parent", "full-even", "state-even", "even-parent")


def positions(g):
    return np.asarray(g, float)[:, :2] * 1000.0


def direction(g, times, z):
    """Antisymmetric lag moment, using only six hours of reference data.

    Dividing the site-pair displacement by 10 + distance gives short pairs
    bounded influence. A repeated position contributes exactly zero.
    """
    x = positions(g)
    scale = np.exp(np.clip(np.asarray(g, float)[:, 2] * 3.0 / 2.2, -1, 1))
    ix = np.asarray(times, int)[:, None] + [-6, -3, 0]
    if ix.min() < 0 or ix.max() >= len(z):
        raise ValueError("Unavailable lagged input")
    h = z[ix].astype(float)
    keep = np.isfinite(h).all(axis=1)
    a, b = np.moveaxis(np.diff(np.where(keep[:, None], h, 0.0), axis=1), 1, 0)
    a *= scale
    b *= scale
    d = x[None, :, :] - x[:, None, :]
    r = np.linalg.norm(d, axis=-1)
    w = d * (np.exp(-r / 100.0) / (10 + r))[..., None]
    # a' W b = sum_{i<j} (a_i b_j - b_i a_j) W_ij because W is odd.
    raw = np.column_stack([np.sum((a @ w[..., k]) * b, 1) for k in range(2)])
    length = np.linalg.norm(raw, axis=1, keepdims=True)
    # Account for cancellation when all supported increments are proportional.
    bound = np.sum(abs(a), 1) * np.sum(abs(b), 1)
    valid = (keep.sum(1) >= 2) & (length[:, 0] > 1.0e-14 * bound)
    unit = np.divide(raw, length, out=np.zeros_like(raw), where=valid[:, None])
    assert np.isfinite(unit).all()
    return unit, keep.sum(1)


def lag_basis(q, weights):
    """Return [transition, radial/x/y, earlier site, later site]."""
    q = np.asarray(q, float)
    w = np.asarray(weights, float)
    if w.shape != (7, 8) or w.min() < 0 or w.sum(1).max() > 0.99 + 1e-9:
        raise ValueError("Invalid innovation weights")
    xy = positions(q)
    disp = xy[None] - xy[:, None]
    r = np.linalg.norm(disp, axis=2)
    terms = np.stack([r / 2.0, disp[..., 0] * (2 / 3), disp[..., 1] * (2 / 3)])
    mix = np.zeros((6, len(q), len(q)))
    for j, km in RADII.items():
        coef = np.sqrt(w[:-1, j] * w[1:, j])
        K = kernel(q, q, km, 2.5 if j == 3 else None)
        mix += coef[:, None, None] * K / km
    return mix[:, None] * terms


def projection(name, u):
    """Maps the restricted parameter vector to [eta, beta_x, beta_y]."""
    if name == "even":
        return np.eye(3)[:, :1]
    if name == "odd":
        return np.eye(3)[:, 1:]
    if name == "full":
        return np.eye(3)
    if name in ("state", "reverse"):
        if np.linalg.norm(u) > 1.0 + 1e-10:
            raise ValueError("Invalid direction")
        v = np.asarray(u) * (1 if name == "state" else -1)
        return np.array([[1.0, 0.0], [0.0, v[0]], [0.0, v[1]]])
    raise KeyError(name)


def offdiag(basis, name, u, coefficients):
    if name == "parent":
        return None
    x = coefficients["state" if name == "reverse" else name]
    if np.max(np.linalg.norm(x, axis=1)) > RADIUS + 1e-10:
        raise ValueError("Out-of-range lag coefficients")
    theta = np.asarray(x) @ projection(name, u).T
    return np.einsum("ka,kaij->kij", theta, basis)


def lower_solve(L, value):
    return solve_triangular(L, value, lower=True, check_finite=False)


def moments(S, A, z):
    """Return six unpenalized 3-dimensional systems averaged over fit seeds.

    z[k] is [n, seed] after temporal whitening. Left and right whitening of
    A give D=L_k^{-1} A L_{k+1}^{-T}. The target is v_k v_{k+1}^T.
    """
    n, m = z.shape[1:]
    assert S.shape == (7, n, n) and A.shape == (6, 3, n, n)
    factors = np.linalg.cholesky(S)
    v = [lower_solve(f, b) for f, b in zip(factors, z)]
    normals = []
    rhs = []
    for k in range(6):
        D = np.stack(
            [lower_solve(factors[k + 1], lower_solve(factors[k], a).T).T for a in A[k]]
        )
        U = D.reshape(3, -1)
        normals.append(U @ U.T / n)
        rhs.append((v[k] * (D @ v[k + 1])).sum(axis=(1, 2)) / (n * m))
    return np.stack(normals), np.stack(rhs)


def fit_ball(H, b):
    """Constrained strictly convex quadratic with scalar dual optimization."""
    M = (H + H.T) / 2.0 + RIDGE * np.eye(len(b))
    if np.linalg.eigvalsh(M)[0] <= 0:
        raise ValueError("Indefinite moment system")

    def point(dual):
        return np.linalg.solve(M + dual * np.eye(len(b)), b)

    dual = 0.0
    x = point(dual)
    if np.linalg.norm(x) > RADIUS:
        low = 0.0
        high = np.linalg.norm(b) / RADIUS + 1
        for _ in range(72):
            mid = (low + high) / 2.0
            if np.linalg.norm(point(mid)) > RADIUS:
                low = mid
            else:
                high = mid
        dual = high
        x = point(dual)
    residual = np.linalg.norm(M @ x - b + dual * x)
    gap = max(abs(dual * (np.linalg.norm(x) - RADIUS)), residual)
    if gap > 1e-9 or np.linalg.norm(x) > RADIUS + 1e-12:
        raise ArithmeticError("Constrained fit failed")
    return x, float(dual), float(gap), float(x @ M @ x - 2 * b @ x)


def parts(S, B, z):
    """Exact Gaussian factors in time order via block Cholesky.

    Returns per-lead and per-seed log Jacobian (spatial part) and the
    quadratic term. No inverse, dense space-time array or seed ensemble.
    """
    n, m = z.shape[1:]
    if S.shape != (7, n, n) or (B is not None and B.shape != (6, n, n)):
        raise ValueError("Block size mismatch")
    volume = np.empty((7, m))
    quadratic = np.empty((7, m))
    T, residual = S[0], z[0]
    for k in range(7):
        L = cholesky(T, lower=True, check_finite=False)
        volume[k] = np.log(np.diag(L)).mean()
        v = lower_solve(L, residual)
        quadratic[k] = np.square(v).mean(axis=0)
        if k < 6:
            T, residual = S[k + 1], z[k + 1]
            if B is not None:
                D = lower_solve(L, B[k])
                T = T - D.T @ D
                residual = residual - D.T @ v
    return volume, quadratic


def scores(S, basis, z, volume, u, coefficients):
    """Seven conditional NLLs plus aggregate score, log volume and energy."""
    output = []
    for name in MODELS:
        B = offdiag(basis, name, u, coefficients)
        logdet, quad = parts(S, B, z)
        total = logdet + volume
        factors = 0.5 * np.log(2 * np.pi) + total + 0.5 * quad
        score = np.vstack([factors.mean(0), total.mean(0), quad.mean(0), factors])
        output.append(score.T)
    return np.stack(output)
