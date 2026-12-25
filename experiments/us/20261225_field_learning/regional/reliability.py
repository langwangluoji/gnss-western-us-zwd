"""Bounded interpolation between a neural and an ordinary kriging estimate.

The fitted objective uses station-wise roots. Its quadratic forms are sufficient
statistics of the calibration examples. They have dimension at most 17 by 17.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

PENALTY = 0.1
FEATURES = ("distance", "height", "dispersion", "disagreement")
CORNERS = {w: np.asarray(list(product((0, 1), repeat=w))) for w in (2, 4)}
EXPERTS = ("half_wide", "scalar", "geometry", "context")
COMPARISONS = (
    ("scalar", "wide"),
    ("scalar", "relative_aligned"),
    ("geometry", "scalar"),
    ("context", "geometry"),
    ("context", "scalar"),
    ("context", "half_wide"),
    ("context", "wide"),
    ("context", "relative_aligned"),
)


def covariates(g, q, values):
    """Only contemporaneous measured references. Heights are in units of 3 km."""
    g, q, values = (np.asarray(x, dtype=float) for x in (g, q, values))
    dx = 1000 * cdist(q[:, :2], g[:, :2])
    dz = (g[None, :, 2] - q[:, None, 2]) * 3.0
    patterns, inverse = np.unique(np.isfinite(values), axis=0, return_inverse=True)
    out = np.full((len(values), len(q), 3), np.nan)
    for ix, m in enumerate(patterns):
        assert m.sum() >= 24
        event = np.flatnonzero(inverse.ravel() == ix)
        nearest = np.flatnonzero(m)[np.argsort(dx[:, m], axis=1, kind="stable")[:, :8]]
        v = values[event][:, nearest]
        h = np.take_along_axis(dz, nearest, axis=-1)
        x = v * np.exp(np.clip(h[None] / 2.2, -1, 1))
        out[event, :, 0] = dx[np.arange(len(q)), nearest[:, 0]][None]
        out[event, :, 1] = np.abs(h[None, :, 0])
        out[event, :, 2] = np.std(x, axis=-1)
    assert np.isfinite(out).all()
    return out


def basis(known, difference, count):
    if count == 0:
        return np.ones((*np.shape(difference), 1))
    assert count in CORNERS
    raw = np.concatenate([known, np.abs(difference)[..., None]], -1)[..., :count]
    weights = raw / (raw + np.array([50.0, 0.5, 10.0, 10.0])[:count])
    val = np.ones((*weights.shape[:-1], 1))
    for h in range(count):
        a = weights[..., h : h + 1]
        val = np.stack([val * (1 - a), val * a], -1).reshape(*weights.shape[:-1], -1)
    return val


def sufficient(y, k, f, known, count, minimum=60):
    valid = np.isfinite(y)
    sites = valid.sum(0) >= minimum
    assert sites.any()
    diff = f - k
    x = basis(known, diff, count)
    residual = np.concatenate([(k - y)[..., None], x * diff[..., None]], -1)
    aligned = np.where(valid[..., None], residual, 0).transpose(1, 0, 2)[sites]
    assert np.isfinite(aligned).all()
    n = valid.sum(0)[sites]
    gram = (aligned.transpose(0, 2, 1) @ aligned) / n[:, None, None]
    return gram, len(n), int(n.sum())


def loss(coefficients, gram, scalar=None):
    a = np.r_[1.0, coefficients]
    b = gram @ a
    v = np.sqrt(np.maximum(b @ a, 0.0))
    value = float(v.mean())
    jac = (b[:, 1:] / np.maximum(v[:, None], 1.0e-12)).mean(0)
    if scalar is not None:
        value += PENALTY * np.mean((coefficients - scalar) ** 2)
        jac += 2 * PENALTY * (coefficients - scalar) / len(coefficients)
    return value, jac


@dataclass
class Fit:
    coefficient: np.ndarray
    width: int
    estimate: float
    penalized: float
    gradient: float
    gap: float
    iterations: int
    sites: int
    observations: int

    def apply(self, features, k, f):
        d = f - k
        w = basis(features, d, self.width) @ self.coefficient
        ok = np.isfinite(w)
        assert (w[ok] >= -1e-10).all() and (w[ok] <= 1.0 + 1e-10).all()
        return k + w * d, w


def estimate(y, k, f, known=None, count=0, scalar=None, minimum=60):
    assert (count == 0) == (scalar is None)
    gram, m, n = sufficient(y, k, f, known, count, minimum)
    p = gram.shape[-1] - 1
    start = np.full(p, 0.5 if scalar is None else scalar)
    result = minimize(
        loss,
        start,
        (gram, scalar),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * p,
        options={"ftol": 1.0e-14, "maxiter": 500},
    )
    a = result.x
    risk = loss(a, gram)[0]
    value, grad = loss(a, gram, scalar)
    pg = np.max(np.abs(a - np.clip(a - grad, 0.0, 1.0)))
    # For a convex objective, the linearization at a bounds the loss above optimum.
    gap = float(grad @ (a - (grad < 0.0).astype(float)))
    assert (
        gap < 1.0e-5 and pg < 1.0e-5 and value <= loss(start, gram, scalar)[0] + 1.0e-8
    ), (
        result.message,
        pg,
    )
    sol = Fit(a, count, risk, value, pg, gap, int(result.nit), m, n)
    pred, _ = sol.apply(known, k, f)
    keep = np.isfinite(y).sum(0) >= minimum
    assert np.isfinite(pred[np.isfinite(y)]).all()
    raw = np.sqrt(np.nanmean((pred[:, keep] - y[:, keep]) ** 2, axis=0)).mean()
    np.testing.assert_allclose(risk, raw, atol=1.0e-7, rtol=1.0e-9)
    return sol
