"""Whitened two-sign regression and optimal restricted linear readers."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve, solve_triangular
from scipy.optimize import nnls

from world import VELOCITY, blocks


@dataclass(frozen=True)
class Coordinates:
    root: np.ndarray
    a: np.ndarray
    b: np.ndarray
    d: np.ndarray
    f: np.ndarray

    def transform(self, y):
        return solve_triangular(self.root, y.T, lower=True).T

    def response(self, z):
        """Signed posterior mean, recovered gain and cubic approximation."""
        # Work in the eigenbasis to independently check the likelihood.
        e, p = np.linalg.eigh(self.a)
        u = z @ p
        ratio = (u * u) @ (e / (1 - e**2)) - np.arctanh(e).sum()
        sign = np.tanh(0.5 * ratio)
        linear = z @ self.b.T
        az = z @ self.a
        gain = (sign[:, None] * z - az) @ self.f.T
        first = 0.5 * ((az * z).sum(1) - np.trace(self.a))
        cubic = (first[:, None] * z - az) @ self.d.T
        return sign, linear, gain, cubic

    def energies(self):
        """Return per-output energies and the average of the two Gaussian KLs."""
        e = np.linalg.eigvalsh(self.a)
        total = (self.f * self.d).sum(1)
        cubic = 0.5 * (e * e).sum() * (self.d**2).sum(1) + ((self.d @ self.a) ** 2).sum(
            1
        )
        return total, cubic, float(np.sum(e**2 / (1 - e**2)))


def coordinates(grid, velocity=VELOCITY, tau=12.0):
    cp, bp, _ = blocks(grid, velocity, tau)
    cm, bm, _ = blocks(grid, -velocity, tau)
    l0 = cholesky((cp + cm) * 0.5, lower=True)

    def whiten(a):
        return solve_triangular(l0, a, lower=True)

    a = whiten(whiten((cp - cm) * 0.5).T)
    a = (a + a.T) * 0.5
    b = whiten((bp + bm).T * 0.5).T
    d = whiten((bp - bm).T * 0.5).T - b @ a
    f = solve(np.eye(len(a)) - a @ a, d.T, assume_a="pos").T
    return Coordinates(l0, a, b, d, f)


def kkt(c, b, x, lam, unit):
    v = c @ x - b + lam
    err = max(
        0.0,
        -x.min(),
        -v.min(),
        np.max(np.abs(v * x)),
        abs(x.sum() - 1) if unit else 0.0,
    )
    if err > 2e-7:
        raise ArithmeticError(f"invalid optimum: {err}")
    return err


def simplex(c, b):
    """Minimize x'C x - 2 b'x on x>=0, sum x=1 by an active-set solve."""
    x = np.zeros_like(b)
    x[np.argmin(c.diagonal() - 2 * b)] = 1.0
    working = x > 0
    for _ in range(10 * len(b)):
        ids = np.flatnonzero(working)
        matrix = c[np.ix_(ids, ids)]
        a, r = solve(matrix, np.stack([b[ids], np.ones(len(ids))], 1), assume_a="pos").T
        lam = (a.sum() - 1) / r.sum()
        trial = a - lam * r
        neg = trial < -1e-12
        if neg.any():
            active = x[ids][neg]
            step = np.minimum(1.0, (active / (active - trial[neg])).min())
            x[ids] += step * (trial - x[ids])
            working = x > 1e-12
            x[~working] = 0.0
            continue
        x[ids] = trial
        grad = c @ x - b + lam
        grad[working] = np.inf
        if grad.min() >= -1.0e-9:
            return x, kkt(c, b, x, lam, True)
        working[grad.argmin()] = True
    raise RuntimeError("simplex failed to converge")


def restricted(grid, s):
    c, b, t = blocks(grid, s * VELOCITY)
    root = cholesky(c, lower=True)
    results = []
    for j in range(0, len(b), 7):
        y = b[j]
        w = cho_solve((root, True), y)
        nonnegative, _ = nnls(root.T, solve_triangular(root, y, lower=True))
        gap = kkt(c, y, nonnegative, 0.0, False)
        unit, err = simplex(c, y)

        def risk(x):
            return float(t[j, j] - 2 * y @ x + x @ c @ x)

        raw, nn, normalized = map(risk, (w, nonnegative, unit))
        if not -1.0e-8 <= raw <= nn + 1e-8 <= normalized + 2e-8:
            raise ArithmeticError("constraint ordering")
        results.append(
            dict(
                target=j // 7,
                unrestricted=raw,
                nonnegative=nn,
                simplex=normalized,
                negative_mass=float(np.maximum(-w, 0).sum()),
                kkt=max(gap, err),
            )
        )
    return results
