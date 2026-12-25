"""Fixed-time comparisons when the next observation hour arrives.

Column locations are reference sites, all rows use the same model.
The only newly observed state is lead 1 of the previous forecast.
"""

from functools import lru_cache
import numpy as np

from conditioning import condition, ANALYTIC, SCALE as SCALE
from domain import HERE, STORE
from innovations import trajectory
from likelihood import matrices, atoms
from spectral import basis, PAIR, certificate, EPS

HOME = STORE / "next_hour"
PLAN = HERE / "next_hour_plan.json"
INDEX = HERE / "next_hour_issued.json"
MODES = ("prior", *ANALYTIC, "clock", "fresh")
TARGET = (0, 5)
NAMES = ("now", "h1", "h2", "h3", "h4", "h5", "future5")
SOURCES = (
    "next_hour.py",
    "next_hour_issue.py",
    "conditioning.py",
    "predict.py",
    "innovations.py",
    "thinning.py",
    "likelihood.py",
    "spectral.py",
    "dependence.py",
    "dependence_fit.json",
    "likelihood_fit.json",
    "spectral_fit.json",
    "assess_law.py",
    "spectral_fit.py",
    "lag_law.py",
)


def history(z, rows, mode):
    """One exact common 336-hour history, right-aligned for the prior."""
    if mode not in ("prior", "clock", "fresh"):
        raise KeyError(mode)
    rows = np.asarray(rows, int)
    if rows.min() < 336 or rows.max() >= len(z):
        raise ValueError("Invalid cutoff")
    out = np.full((len(rows), z.shape[-1], 337), np.nan, dtype=z.dtype)
    lead = int(mode == "prior")
    out[:, :, lead : lead + 336] = z[rows[:, None] + np.arange(-336, 0)].transpose(
        0, 2, 1
    )
    if mode == "fresh":
        out[:, :, -1] = z[rows]
    return out


def same_lag(g, queries, params):
    """Innovation S0 and S1, keeping only columns for measured receivers."""
    n = len(queries)
    both = np.concatenate((queries, g))
    w = np.array([params[tag][:2] for tag in ("broad_ml", "field_ml")])
    if np.any(w < 0) or w.sum(-1).max() > 0.99 + 1e-8:
        raise ValueError("Invalid mixture")
    mats = matrices(g, both)

    @lru_cache(maxsize=8)
    def lookup(flags):
        mask = np.frombuffer(flags, dtype=bool)
        atoms_r = atoms(mats, mask)[:, :, n:]
        values = (w @ atoms_r.reshape(len(atoms_r), -1)).reshape(
            2, 2, len(both), len(g)
        )
        j = np.arange(len(g))
        values[:, :, n + j, j] = 1.0
        return values

    return lambda active: lookup(np.asarray(active, bool).tobytes())


def different_lags(q, g, weights, x):
    """C[a,b,i,j] = correlation between innovation a at i and b at R_j.

    Keep only b = 0 or 1. Spatial reversal commutes with the certificate
    by a diagonal orthogonal change of signs. Synchronous terms are zero
    here and enter separately through same_lag.
    """
    all_sites = np.concatenate([q, g])
    features = basis(all_sites, weights)
    n = len(q)
    result = []
    for sign in (1.0, -1.0):
        coef = x * np.array([1, sign, sign])
        assert np.linalg.eigvalsh(certificate(coef))[0] >= EPS - 1e-9
        part = np.zeros((7, 2, len(all_sites), len(g)))
        for j, (a, b) in enumerate(PAIR):
            if a > 1:
                continue
            v = np.einsum("k,kij->ij", coef[j], features[j])
            part[b, a] = v.T[:, n:]
            if b <= 1:
                part[a, b] = v[:, n:]
        result.append(part)
    return result


def blocks(factors, rho, ok, same, different):
    """Covariances of (R_1,R_1) and (Q_1:6,R_1) without a dense forecast."""
    js = np.flatnonzero(ok)
    n = len(factors) - len(ok)
    ids = n + js
    f = factors[ids, 1]
    rr = f @ f.T
    np.fill_diagonal(rr, 1.0)
    yield "neural", rr, factors[:n, 1:] @ f.T
    L = np.linalg.cholesky(trajectory(factors, rho))
    left = L[:n, 1:, :]
    right = L[ids, 1, :2]
    # Vectors of (0,1) contributions at the measured locations.
    for label, sync in zip(("broad", "field"), same):
        pair = sync[:, :, js].transpose(1, 0, 2) * right.T
        obs = (pair[ids] * right[:, :, None]).sum(axis=1)
        cross = left[:, :, :2] @ pair[:n]
        yield label, obs, cross
        if label == "field":
            for tag, signed in zip(("spectral", "reverse"), different):
                # Multiply on the right first. R_1 has exactly two factors.
                extra = (
                    signed[:, 0][:, :, js] * right[:, 0]
                    + signed[:, 1][:, :, js] * right[:, 1]
                ).transpose(1, 0, 2)
                xx = obs + (extra[ids, :2] * right[:, :, None]).sum(axis=1)
                yield tag, xx, cross + left @ extra[:n]


def assimilate(means, std, factors, rho, observed, same, different):
    n = len(means) - len(observed)
    ok = np.isfinite(observed)
    innovation = (observed[ok] - means[n:, 1][ok]) / std[n:, 1][ok]
    m = means[:n, 1:]
    s = std[:n, 1:]
    for tag, corr, cross in blocks(factors, rho, ok, same, different):
        np.testing.assert_allclose(corr.T, corr, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.diag(corr), 1.0, rtol=0, atol=1e-12)
        move, scale = condition(corr, cross, innovation)
        yield tag, m + s * move, s * scale
