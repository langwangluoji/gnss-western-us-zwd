"""Structured Gaussian laws. No samples or observations are opened on import.

Two representations are used. For the neural law, one block per site plus a
global low-rank factor. For the innovation laws, a lower triangular factor
per site transforms independent spatial fields, one per future innovation.
"""

import numpy as np
from scipy.linalg import solve_triangular

from innovations import trajectory


def logdiag(lower):
    return float(np.log(np.diagonal(lower, axis1=-2, axis2=-1)).sum())


def square(x):
    return float(np.dot(x.ravel(), x.ravel()))


def score_parts(y, mu, sigma, chol, spatial=None, features=None):
    """Exact negative log density per scalar on one complete issue.

    Data are [site, lead]. chol is a lower time factor for each site.
    A rank correction is added to the block covariance, whereas spatial
    correlations couple whitened coordinates. Supply at most one.
    """
    assert spatial is None or features is None
    if y.shape != mu.shape or y.shape != sigma.shape or np.any(sigma <= 0):
        raise ValueError("Invalid complete panel")
    n, h = y.shape
    z = (y - mu) / sigma
    u = np.linalg.solve(chol, z[..., None])[..., 0]
    logroot = np.log(sigma).sum() + logdiag(chol)
    mass = square(u)
    if spatial is not None:
        c = np.linalg.cholesky(spatial)
        logroot += logdiag(c)
        mass = square(np.linalg.solve(c, u.T[..., None]))
    if features is not None:
        k = features.shape[-1]
        v = np.linalg.solve(chol, features).reshape(n * h, k)
        small = np.linalg.cholesky(np.eye(k) + v.T @ v)
        logroot += logdiag(small)
        mass -= square(
            solve_triangular(small, v.T @ u.ravel(), lower=True, check_finite=False)
        )
    if mass < -1.0e-5 or not np.isfinite(logroot + mass):
        raise ValueError("Invalid determinant or quadratic form")
    nll = 0.5 * np.log(2 * np.pi) + (logroot + 0.5 * mass) / y.size
    return np.array([nll, logroot / y.size, mass / y.size])


def dense(chol, spatial=None, features=None):
    """Explicit unit-scale covariance for unit tests on small panels."""
    assert spatial is None or features is None
    n, h, _ = chol.shape
    if spatial is None:
        spatial = np.broadcast_to(np.eye(n), (h, n, n))
    matrix = np.einsum("iak,kij,jbk->iajb", chol, spatial, chol, optimize=True).reshape(
        n * h, n * h
    )
    if features is not None:
        U = features.reshape(n * h, -1)
        matrix += U @ U.T
    return matrix


def pair(chol, i, a, j, b, spatial=None, features=None):
    """Correlation for an ordered list of pairs between lead a and lead b."""
    prod = chol[i, a] * chol[j, b]
    if spatial is None:
        corr = prod.sum(-1) * (i == j)
    else:
        corr = (prod * spatial[:, i, j].T).sum(-1)
    if features is not None:
        corr += (features[i, a] * features[j, b]).sum(-1)
    return corr


def mean_variance(sigma, chol, spatial=None, features=None):
    """Variance of the equal-site average at each lead, in squared mm."""
    n = len(sigma)
    scaled = chol * sigma[..., None] / n
    if spatial is None:
        ans = np.square(scaled).sum(axis=(0, 2))
    else:
        vals = scaled.transpose(2, 0, 1)
        ans = (vals * (spatial @ vals)).sum(axis=(0, 1))
    if features is not None:
        ans += np.square((features * sigma[..., None]).mean(0)).sum(-1)
    return ans


def laws(f, r, spatial, temporal_1, perm=None):
    """Dictionary of (Cholesky factor, per-lead spatial matrices, additive factors)."""
    n, h, k = f.shape
    local = trajectory(f, r, local=True)
    prod = f @ f.transpose(0, 2, 1)
    learned = np.linalg.cholesky(prod + local)
    time = temporal_1 ** np.abs(np.subtract.outer(np.arange(h), np.arange(h)))
    common = np.broadcast_to(np.linalg.cholesky(time), (n, h, h))
    eye = np.broadcast_to(np.eye(h), (n, h, h))
    result = dict(
        independent=(eye, None, None),
        sites=(learned, None, None),
        neural=(np.linalg.cholesky(local), None, f),
        shrink=(
            np.linalg.cholesky(0.99 * local + 0.01 * time),
            None,
            np.sqrt(0.99) * f,
        ),
        stationary=(common, spatial["stationary"], None),
        conditioned=(common, spatial["conditioned"], None),
        mixture=(common, spatial["mixture"], None),
        fixed_geometry=(learned, spatial["mixture"], None),
        stationary_innovation=(learned, spatial["stationary_innovation"], None),
        common_ar=(common, spatial["innovation"], None),
        innovation=(learned, spatial["innovation"], None),
    )
    for name, corr in spatial.items():
        if name.endswith("_ml"):
            result[name] = (learned, corr, None)
    if perm is not None:
        fp, rp = perm
        result["permuted"] = (
            np.linalg.cholesky(trajectory(fp, rp, local=True)),
            None,
            fp,
        )
    return result


def geometry_laws(matrix_lookup, mixture, innov):
    """Build correlations once per availability mask. Require the recorded fits."""

    def combine(row):
        if row.get("neural", 0.0) != 0:
            raise ValueError(
                "Precondition for the separable geometry control is not met"
            )
        static, conditioned = matrix_lookup[(row["km"], row["height"])]
        cov = row["stationary"] * static + row["conditioned"] * conditioned
        cov.flat[:: len(cov) + 1] += row["local"]
        return cov

    if not np.isclose(mixture["shrink"]["neural"], 0.99):
        raise ValueError("Unexpected shrinkage setting")
    full = {
        k: np.broadcast_to(
            combine(mixture[k]), (7,) + next(iter(matrix_lookup.values()))[0].shape
        )
        for k in ("stationary", "conditioned", "mixture")
    }
    for name, key in (("stationary_innovation", "stationary"), ("innovation", "both")):
        full[name] = np.stack([combine(v) for v in innov[key]])
    return full


def summary_score(left, right, correlation, sa, sb, dy, dmu):
    """Bivariate Gaussian log score and order-two variogram diagnostics.

    left, right are standardized errors. dy, dmu are observed and mean
    increments, oriented identically. The order-two score is in mm^4.
    """
    det = 1.0 - correlation**2
    if np.any(det <= 0):
        raise ValueError("Singular pair covariance")
    q = (left**2 + right**2 - 2 * correlation * left * right) / det
    nll = np.log(2 * np.pi * sa * sb) + 0.5 * (np.log(det) + q)
    variance = sa**2 + sb**2 - 2 * sa * sb * correlation
    forecast = dmu**2 + variance
    return dict(
        nll=nll,
        vs2=(dy**2 - forecast) ** 2,
        variance=variance,
        gamma=0.5 * forecast,
        rho=correlation,
        coverage90=(np.abs(dy - dmu) <= 1.6448536269514722 * np.sqrt(variance)).astype(
            float
        ),
        cover95=(q <= 5.991464547107979).astype(float),
    )
