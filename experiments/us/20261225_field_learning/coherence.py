"""Covariance modulation with a sitewise, bounded variance share."""

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri, dpotrs
from scipy.spatial.distance import cdist
from scipy.special import logit, expit
from domain import HERE, read, digest

CEILING = 0.99
RIDGE = 0.0001
COVARIATES = ("intercept", "distance", "height", "log_sd")
FEATURES = {"support": (0, 1, 2), "spread": (0, 3), "combined": (0, 1, 2, 3)}
PARENT = "field_ml"
FIT = HERE / "coherence_fit.json"


def anchor():
    src = read(HERE / "likelihood_fit.json")
    assert all(digest(HERE / k) == v for k, v in src["inputs"].items())
    weights = np.asarray(src["models"][PARENT])
    b = weights.sum(axis=1)
    assert np.all((b > 0) & (b < CEILING)) and weights.min() >= 0
    return weights, b


def support(g, q, mask):
    """Current nearest site. A stable tie uses the first stored reference."""
    g = np.asarray(g, float)
    q = np.asarray(q, float)
    d = cdist(q[:, :2], g[:, :2]) * 1000
    dz = np.abs(q[:, None, 2] - g[None, :, 2]) * 3
    ok, inverse = np.unique(mask, axis=0, return_inverse=True)
    assert ok.any(1).all()
    rows = []
    i = np.arange(len(q))
    for valid in ok:
        j = np.argmin(np.where(valid[None], d, np.inf), axis=1)
        rows.append(
            np.column_stack([np.log((d[i, j] + 10) / 60), np.tanh(dz[i, j] / 0.5)])
        )
    return np.stack(rows)[inverse.ravel()]


def design(features, sd):
    # The same expression supports [site,lead] and [time,site,lead].
    assert np.all(sd > 0) and features.shape == (*sd.shape[:-1], 2)
    x = np.empty((*sd.shape, len(COVARIATES)), float)
    x[..., 0] = 1
    x[..., 1:3] = features[..., None, :]
    x[..., 3] = np.log(sd / 7.0)
    return x


def share(b, x, theta):
    return CEILING * expit(logit(np.asarray(b) / CEILING) + (x * theta).sum(-1))


def adjust(matrix, p, b):
    """Apply the variance ratio to the off-diagonal. Last axes are (site,site)."""
    assert np.all((p >= 0) & (p <= CEILING))
    u = np.sqrt(p / np.asarray(b)[..., None])
    result = matrix * u[..., None, :] * u[..., :, None]
    ix = np.arange(p.shape[-1])
    result[..., ix, ix] = 1.0
    return result


def loss(matrix, u, p, b):
    """Panel NLL excluding constants, and the gradient in pre-sigmoid logits.

    For T=adjust(S,p,b), v=T^-1 u, the off-diagonal contraction of
    T^-1 - v v^T with T on row i is 1 - (T^-1)_ii - v_i (u_i-v_i).
    Each endpoint contributes half the log-share derivative.
    """
    a = adjust(matrix, p, b)
    c, flag = dpotrf(a.T, lower=False, clean=False, overwrite_a=True)
    if flag:
        raise ValueError("Cholesky failure")
    v, flag = dpotrs(c, u, lower=False, overwrite_b=False)
    if flag:
        raise ValueError("Linear solve failure")
    n = len(v)
    l = (np.log(c.diagonal()).sum() + 0.5 * (u @ v)) / n
    inverse, flag = dpotri(c, lower=False, overwrite_c=True)
    if flag:
        raise ValueError("Inverse failure")
    grad = (1 - p / CEILING) * (1 - inverse.diagonal() - v * (u - v)) / (2 * n)
    return l, grad


def objective(theta, rows, b, k, columns, ridge=RIDGE):
    loc = logit(b / CEILING)
    total = 0.0
    gradient = np.zeros(4)
    expanded = np.zeros(4)
    expanded[list(columns)] = theta
    n = 0
    for S, examples in rows:
        for features, z in examples:
            x = features[:, k]
            p = CEILING * expit(loc + x @ expanded)
            score, d = loss(S[k], z[:, k], p, b)
            total += score
            gradient += d @ x
            n += 1
    return total / n + ridge * (theta @ theta), gradient[
        list(columns)
    ] / n + 2 * ridge * theta
