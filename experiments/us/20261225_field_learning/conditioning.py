"""Update a sparse graph with held reference reports at the current hour.

The geometry and first innovation have no verification dependency. We only
form cross-blocks with the new locations, never a dense 7Q-by-7Q matrix
during inference. All input histories have a single explicit cutoff.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

from domain import HERE, STORE, read
import thinning
from innovations import trajectory
from likelihood import matrices, atoms
from spectral import basis, LEFT, RIGHT

PLAN = HERE / "conditioning_plan.json"
GROUPS = HERE / "regional/western_reference_folds.csv"
HOME = STORE / "conditioning"
INDEX = HERE / "conditioning_issued.json"
ANALYTIC = ("neural", "broad", "field", "spectral", "reverse")
MODES = ("prior", *ANALYTIC, "current", "history")
SCALE = np.asarray(read(HERE / "dependence_fit.json")["scale"])


def distinct(first, second, group):
    """One additional index per new component, with no data-dependent choice."""
    if not np.all(first <= second):
        raise ValueError("Non-nested setup")
    candidates = np.flatnonzero(second & ~np.isin(group, group[first]))
    _, keep = np.unique(group[candidates], return_index=True)
    return candidates[np.sort(keep)]


def layout(data):
    ix, masks, _ = thinning.sample(data)
    groups = pd.read_csv(GROUPS, dtype={"station": str}).set_index("station")
    assert groups.index.is_unique and len(groups) == 182
    g = groups.loc[data["refs"], "group"].to_numpy()
    assert len(np.unique(g)) == 173
    for policy in thinning.TYPES:
        for j in range(thinning.N):
            key = f"{policy}_48_{j}"
            first = masks[key]
            nxt = distinct(first, masks[f"{policy}_96_{j}"], g)
            assert first.sum() == 48 and 1 <= len(nxt) <= 48
            assert not np.isin(g[nxt], g[first]).any()
            assert len(np.unique(g[nxt])) == len(nxt)
            yield key, ix, first, nxt


def history(z, rows, first, nxt, mode):
    """Never fill a continuous table for single-hour insertions."""
    x = np.asarray(z)
    rows = np.asarray(rows, dtype=int)
    if rows.min() < 336 or rows.max() >= len(x) or first[nxt].any():
        raise ValueError("Invalid cutoff or overlapping receivers")
    take = first.copy()
    if mode == "history":
        take[nxt] = True
    elif mode not in ("prior", "current"):
        raise ValueError(mode)
    out = np.full((len(rows), x.shape[1], 337), np.nan, dtype=x.dtype)
    idx = rows[:, None, None] + np.arange(-336, 1)
    out[:, take, :] = x[idx, np.flatnonzero(take)[:, None]]
    if mode == "current":
        out[:, nxt, -1] = x[rows[:, None], nxt]
    return out


def condition(corr, cross, error):
    """Return shift and posterior SD fraction for standardised predictions."""
    n = len(error)
    if corr.shape != (n, n) or cross.shape[-1] != n:
        raise ValueError("Update matrix mismatch")
    if n == 0:
        return np.zeros(cross.shape[:-1]), np.ones(cross.shape[:-1])
    root = np.linalg.cholesky(corr)
    stack = np.column_stack([error, cross.reshape(-1, n).T])
    z = solve_triangular(root, stack, lower=True, check_finite=False)
    move = (z[:, 0] @ z[:, 1:]).reshape(cross.shape[:-1])
    reduction = np.square(z[:, 1:]).sum(0).reshape(cross.shape[:-1])
    if not np.isfinite(move).all() or not np.all((reduction >= 0) & (reduction < 1)):
        raise ArithmeticError("Inconsistent conditional variance")
    return move, np.sqrt(1 - reduction)


def field_prior(g, q, present, params):
    """S0 restricted to first innovation. Cache by actual support."""
    valid, ids = np.unique(present, axis=0, return_inverse=True)
    ids = ids.ravel()
    dictionary = matrices(g, q)
    w = np.stack([params[k][0] for k in ["broad_ml", "field_ml"]])
    if np.any(w < 0) or w.sum(-1).max() > 0.99 + 1e-8:
        raise ValueError("Invalid mixture")

    @lru_cache(maxsize=190)
    def lookup(key):
        a = atoms(dictionary, valid[key])
        result = (w @ a.reshape(len(a), -1)).reshape(2, len(q), len(q))
        result[:, np.arange(len(q)), np.arange(len(q))] = 1
        return result

    return lambda t: lookup(int(ids[t]))


def directional(q, count, weights, x):
    """Cor(innovation at Q, lead k; innovation at B, lead 0), k=1..6.

    Spectral basis has earlier locations in its rows. The transpose below
    places Q in rows and B in columns. Negating both odd components is
    equivalent to reversing the spatial separation.
    """
    use = np.flatnonzero(LEFT == 0)
    np.testing.assert_array_equal(RIGHT[use], np.arange(1, 7))
    a = basis(q, weights)[use, :, count:, :count].swapaxes(-1, -2)
    results = []
    for sign in (1, -1):
        b = x[use] * [1, sign, sign]
        results.append(np.einsum("kd,kdij->ikj", b, a))
    return results


def blocks(f, r, n, first, direction, observed):
    """All selected covariances use identical marginal and within-site laws."""
    js = np.flatnonzero(observed)
    added = n + js
    if len(f) != n + len(observed):
        raise ValueError("Wrong number of sites")
    active_factor = f[added, 0]
    neural = active_factor @ active_factor.T
    np.fill_diagonal(neural, 1.0)
    yield "neural", neural, f[:n] @ active_factor.T
    chol = np.linalg.cholesky(trajectory(f[:n], r[:n]))
    for method, s in zip(("broad", "field"), first):
        plain = chol[:, :, :1] * s[:n, None, added]
        obs = s[np.ix_(added, added)]
        yield method, obs, plain
        if method == "field":
            for name, signed in zip(("spectral", "reverse"), direction):
                change = chol[:, :, 1:] @ signed[:, :, js]
                assert np.max(np.abs(change[:, 0]), initial=0) == 0
                yield name, obs, plain + change


def update(mu, sigma, factors, memory, y, first, direction):
    n = len(mu) - len(y)
    ok = np.isfinite(y)
    z = (y[ok] - mu[n:, 0][ok]) / sigma[n:, 0][ok]
    result = {}
    for name, corr, cross in blocks(factors, memory, n, first, direction, ok):
        gain, prop = condition(corr, cross, z)
        result[name] = (mu[:n] + sigma[:n] * gain, sigma[:n] * prop)
    for name in ("spectral", "reverse"):
        for v, v0 in zip(result[name], result["field"]):
            np.testing.assert_allclose(v[:, 0], v0[:, 0], atol=2e-11, rtol=0)
    return result
