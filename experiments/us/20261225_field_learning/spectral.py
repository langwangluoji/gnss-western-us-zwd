"""Space-time cross spectra with zeros on every within-site lag diagonal.

The positivity certificate is independent of query count. Its three blocks
encode the value and the two horizontal frequencies. Fits solve a strictly
convex moment problem with one matrix inequality and a checked dual bound.
"""

import numpy as np
from scipy.linalg import block_diag, cho_solve
from lag_law import lower_solve, positions, RADII, RIDGE
from dependence import kernel

LEFT, RIGHT = np.triu_indices(7, 1)
ADJ = RIGHT == LEFT + 1
PAIR = tuple(zip(LEFT.tolist(), RIGHT.tolist()))
EPS = 0.01
LAMBDA = 1e-8
FITS = ("adjacent", "even", "full", "state")
MODEL = ("parent", "ball", *FITS, "reverse", "shuffled")
FAMILY = ("adjacent-ball", "full-adjacent", "full-even", "state-full", "state-shuffled")


def basis(q, weights):
    """For each unordered time pair the components refer to earlier x later."""
    q = np.asarray(q, float)
    xy = positions(q)
    d = xy[None] - xy[:, None]
    terms = np.stack(
        [np.linalg.norm(d, axis=2) / 2, 2 * d[..., 0] / 3, 2 * d[..., 1] / 3]
    )
    mix = np.zeros((len(PAIR), len(q), len(q)))
    for j, km in RADII.items():
        coef = np.sqrt(weights[LEFT, j] * weights[RIGHT, j])
        mix += coef[:, None, None] * (kernel(q, q, km, 2.5 if j == 3 else None) / km)
    return mix[:, None] * terms


def moments(S, A, z):
    """Spatial whitening is per lead on the observed complete panel."""
    n, m = z.shape[1:]
    assert z.shape == (7, n, m) and A.shape == (21, 3, n, n)
    L = np.linalg.cholesky(S)
    v = np.stack([lower_solve(c, u) for c, u in zip(L, z)])
    H = np.zeros((21, 3, 3))
    b = np.zeros((21, 3))
    for p, (i, j) in enumerate(PAIR):
        D = np.stack([lower_solve(L[j], lower_solve(L[i], a).T).T for a in A[p]])
        U = D.reshape(3, -1)
        H[p] = U @ U.T / n
        b[p] = np.sum((D @ v[j]) * v[i], axis=(1, 2)) / (m * n)
    return H, b


def matrices(x):
    x = np.asarray(x, float)
    assert x.shape == (21, 3)
    t = np.zeros((3, 7, 7))
    t[:, LEFT, RIGHT] = x.T
    t[:, RIGHT, LEFT] = x.T * np.array([[1.0], [-1.0], [-1.0]])
    return t


def certificate(x):
    A, X, Y = matrices(x)
    z = np.zeros((7, 7))
    d = np.eye(7) - A / 2
    return np.block([[np.eye(7) + A, X, Y], [-X, d, z], [-Y, z, d]])


def spectral_matrix(x, omega):
    """Normalized spectrum with the positive exponential factor removed."""
    tx, ty = np.asarray(omega)
    p = tx**2 + ty**2
    A, X, Y = matrices(x)
    return np.eye(7) + ((1 - p / 2) * A + 2j * (tx * X + ty * Y)) / (1 + p)


def layout(model):
    rows = np.flatnonzero(ADJ) if model == "adjacent" else np.arange(21)
    dim = {"adjacent": 3, "even": 1, "full": 3, "state": 2}[model]
    return rows, dim


def lift(x, model, u=(1.0, 0.0)):
    use, d = layout(model)
    out = np.zeros((21, 3))
    param = np.asarray(x).reshape(len(use), d)
    out[use, :d] = param
    if model == "state":
        if np.linalg.norm(u) > 1 + 1e-10:
            raise ValueError("Invalid projected direction")
        out[:, 1:] = param[:, 1, None] * np.asarray(u)[None, :]
    return out


def derivatives(model):
    ix, d = layout(model)
    return np.stack(
        [certificate(lift(e, model)) - np.eye(21) for e in np.eye(len(ix) * d)]
    )


def objective(x, M, b, deriv, penalty, order=2):
    """Quadratic minus barrier log determinant, with exact derivatives."""
    p = len(x)
    C = (1 - EPS) * np.eye(21) + np.einsum("p,pij->ij", x, deriv)
    L = np.linalg.cholesky(C)
    value = x @ M @ x - 2 * (b @ x) - 2 * penalty * np.log(np.diag(L)).sum()
    if order == 0:
        return value
    Y = penalty * cho_solve((L, True), np.eye(21), check_finite=False)
    gradient = 2 * (M @ x - b) - np.einsum("ij,pji->p", Y, deriv)
    # x solves the unconstrained Lagrangian at fixed dual Y up to this
    # gradient. Completing that square gives the exact primal-dual gap.
    gap = 21 * penalty + 0.25 * gradient @ np.linalg.solve(M, gradient)
    if order == 1:
        return value, gradient, gap
    V = (Y @ deriv) / np.sqrt(penalty)
    hessian = 2 * M + V.reshape(p, -1) @ V.transpose(0, 2, 1).reshape(p, -1).T
    return value, gradient, gap, (hessian + hessian.T) / 2


def solve(H, b, model):
    """Interior point method with explicit feasibility and dual checks."""
    use, d = layout(model)
    M = block_diag(*H[use]) + RIDGE * np.eye(len(use) * d)
    rhs = b[use].reshape(-1)
    assert M.shape == (len(rhs), len(rhs)) and np.linalg.eigvalsh(M)[0] > 0
    D = derivatives(model)
    x = np.zeros(len(rhs))
    n = 0
    for penalty in np.geomspace(0.01, LAMBDA, 13):
        for _ in range(96):
            f, g, gap, c = objective(x, M, rhs, D, penalty)
            if gap - 21 * penalty < 1e-10:
                break
            v = -np.linalg.solve(c, g)
            slope = v @ g
            if not slope < 0:
                raise ArithmeticError("Gradient is not a descent direction")
            step = 1.0
            for _ in range(64):
                probe = x + step * v
                try:
                    t = objective(probe, M, rhs, D, penalty, order=0)
                    if t <= f + 0.01 * step * slope + 1e-15:
                        x = probe
                        break
                except np.linalg.LinAlgError:
                    pass
                step *= 0.5
            else:
                raise ArithmeticError("Could not restore feasibility")
            n += 1
    _, gradient, gap = objective(x, M, rhs, D, LAMBDA, order=1)
    smallest = np.linalg.eigvalsh(certificate(lift(x, model)))[0]
    value = x @ M @ x - 2 * rhs @ x
    if not (gap < 5e-7 and smallest >= EPS - 1e-9 and value <= 1e-6):
        raise ArithmeticError(str((model, gap, smallest, value)))
    return x.reshape(len(use), d), dict(
        steps=n,
        objective=float(value),
        gap=float(gap),
        min_eigenvalue=float(smallest),
        gradient=float(np.linalg.norm(gradient)),
    )


def parameters(name, fits, ball, u, previous=None):
    if name == "parent":
        return np.zeros((21, 3))
    if name == "ball":
        return lift(ball, "adjacent")
    if name in ("reverse", "shuffled"):
        return lift(
            fits["state"], "state", -np.asarray(u) if name == "reverse" else previous
        )
    return lift(fits[name], name, u)


def covariance(S, A, x):
    """Explicit temporal blocks, all sites for one lead before the next."""
    n = S.shape[-1]
    # The correlation blocks obey Cov(xi_ik,xi_iL)=0 when k!=L.
    C = np.empty((7, n, 7, n))
    C[np.arange(7), :, np.arange(7), :] = S
    B = np.einsum("pa,paij->pij", x, A)
    C[LEFT, :, RIGHT, :] = B
    C[RIGHT, :, LEFT, :] = B.transpose(0, 2, 1)
    return C.reshape(7 * n, 7 * n)
