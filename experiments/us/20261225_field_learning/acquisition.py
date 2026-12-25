"""Choose reporting stations using only the sparse prior and geometry.

An order is local to a fixed candidate list. No B values, verification
measurements, or verification masks are arguments of the selectors.
"""

import numpy as np
from scipy.spatial.distance import cdist

from domain import HERE, STORE

PLAN = HERE / "acquisition_plan.json"
INDEX = HERE / "acquisition_issued.json"
HOME = STORE / "acquisition"
BUDGET = (1, 4, 8, 16)
K = BUDGET[-1]
LABELS = ("random", "spread", "cover", "neural", "broad", "unit", "field")
BASE = 28122026


def path(name, seed):
    return HOME / f"{name}_{seed}.npz"


def nearest(queries, active, candidates, count, cover):
    """Use either distances to reports at Q or distances at the candidates."""
    points = queries if cover else candidates
    here = cdist(points, active).min(1)
    other = cdist(points, candidates)
    used = np.zeros(len(candidates), dtype=bool)
    keep = []
    for _ in range(count):
        if cover:
            scores = -np.minimum(here[:, None], other).sum(axis=0)
        else:
            scores = here.copy()
        scores[used] = -np.inf
        j = np.argmax(scores)
        keep.append(j)
        used[j] = True
        here = np.minimum(here, other[:, j])
    return np.array(keep)


def greedy(matrix, scale, count):
    """Maximise conditional trace reduction one report at a time.

    Inputs use the site's calibrated units at Q and standard units at B.
    Eliminate one column via the conditional covariance rank-one formula.
    """
    n = len(scale)
    a = matrix[n:, n:].copy()
    p = matrix[:n, n:] * scale[:, None]
    m = len(a)
    if not 0 <= count <= m:
        raise ValueError("Invalid budget")
    seen = np.zeros(m, dtype=bool)
    keep = []
    for _ in range(count):
        d = a.diagonal().copy()
        d[seen] = 1
        if d.min() <= 0:
            raise ArithmeticError("Nonpositive conditional variance")
        v = np.einsum("ij,ij->j", p, p) / d
        v[seen] = -np.inf
        j = np.argmax(v)
        keep.append(j)
        seen[j] = True
        w = a[:, j] / np.sqrt(d[j])
        coeff = p[:, j] / np.sqrt(d[j])
        p -= coeff[:, None] * w
        a -= w[:, None] * w
    return np.array(keep, dtype=int)


def select(q, a, b, scale, neural, broad, field, rng, count=K):
    """Indices relative to currently reporting candidates."""
    n, m = len(q), len(b)
    assert scale.shape == (n,) and 0 < count <= m and len(a)
    assert all(z.shape == (n + m, n + m) for z in (neural, broad, field))
    assert np.all(scale > 0)
    ranks = [
        rng.permutation(m)[:count],
        nearest(q, a, b, count, cover=False),
        nearest(q, a, b, count, cover=True),
        greedy(neural, scale, count),
        greedy(broad, scale, count),
        greedy(field, np.ones(n), count),
        greedy(field, scale, count),
    ]
    ranks = np.stack(ranks)
    assert ranks.shape == (len(LABELS), count)
    assert (np.diff(np.sort(ranks, axis=1), axis=1) > 0).all()
    return ranks


def decode(qmean, qsd, corr, ranks, observed, bmean, bsd, budgets=BUDGET):
    """One Cholesky factor per ordering supplies all the nested decisions.

    Only entries indexed by a prefix are included in its update. Later
    readings in the order cannot change the leading Cholesky block.
    """
    n = len(qmean)
    assert qmean.shape == qsd.shape == (n,)
    assert corr.shape == (n + len(bmean), n + len(bmean))
    assert bmean.shape == bsd.shape == observed.shape
    assert len(ranks.shape) == 2 and max(budgets) <= ranks.shape[1]
    assert ranks.min() >= 0 and ranks.max() < len(bmean)
    ix = n + ranks
    z = (observed[ranks] - bmean[ranks]) / bsd[ranks]
    obs = corr[ix[..., None], ix[:, None, :]]
    design = corr[ix, :n]
    chol = np.linalg.cholesky(obs)
    y = np.concatenate([z[..., None], design], axis=2)
    white = np.empty_like(y)
    # Forward substitution avoids separately inverting each prefix. In
    # particular there is no multiplication by any future row of y.
    for j in range(ranks.shape[1]):
        change = np.einsum("bi,bin->bn", chol[:, j, :j], white[:, :j, :])
        white[:, j] = (y[:, j] - change) / chol[:, j, j, None]
    take = np.asarray(budgets) - 1
    shift = np.cumsum(white[..., 1:] * white[..., :1], axis=1)[:, take]
    drop = np.cumsum(np.square(white[..., 1:]), axis=1)[:, take]
    assert drop.min() >= 0 and drop.max() < 1
    return np.stack([qmean + qsd * shift, qsd * np.sqrt(1 - drop)], axis=-2)
