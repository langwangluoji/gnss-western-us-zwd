"""Dense and counterfactual tests for one-shot report acquisition."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from acquisition import select, greedy, nearest, decode, LABELS, BUDGET


def setup(seed=1, n=13, m=23):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 2))
    a = rng.normal(size=(11, 2))
    b = rng.normal(size=(m, 2))
    sd = rng.uniform(2, 20, size=n)
    kernels = []
    for _ in range(3):
        f = rng.normal(size=(n + m, 10))
        C = f @ f.T + np.eye(n + m)
        s = np.sqrt(C.diagonal())
        kernels.append(C / np.outer(s, s))
    return (q, a, b, sd, *kernels), rng


def gain(C, sd, idx):
    n = len(sd)
    if len(idx) == 0:
        return 0
    B = n + np.asarray(idx)
    v = C[:n, B] * sd[:, None]
    return np.trace(v @ np.linalg.solve(C[np.ix_(B, B)], v.T))


def test_greedy_every_prefix_and_station_geometry():
    args, rng = setup()
    ranks = select(*args, rng)
    q, a, b, sd, neural, broad, field = args
    for tag, rank in zip(LABELS, ranks):
        if tag == "random":
            assert len(np.unique(rank)) == max(BUDGET)
            continue
        for j, selected in enumerate(rank):
            used = rank[:j]
            if tag in ("spread", "cover"):
                A = np.vstack([a, b[used]])
                if tag == "spread":
                    costs = cdist(b, A).min(1)
                else:
                    costs = np.array(
                        [-cdist(q, np.vstack([A, v])).min(1).sum() for v in b]
                    )
            else:
                C = dict(neural=neural, broad=broad).get(tag, field)
                s = np.ones_like(sd) if tag == "unit" else sd
                costs = np.array(
                    [
                        -np.inf if k in used else gain(C, s, np.r_[used, k])
                        for k in range(len(b))
                    ]
                )
            costs[used] = -np.inf
            assert selected == np.argmax(costs)
    with pytest.raises(ValueError):
        greedy(field, sd, len(b) + 1)


def test_permute_and_tie():
    args, rng = setup(3, n=53)
    q, a, b, sd, *laws = args
    # Each candidate has a unique nearby target, making every cover
    # improvement positive. The explicit tie case below uses a single order.
    q[: len(b)] = b + 1e-5
    order = select(*args, rng)
    i, j = rng.permutation(len(q)), rng.permutation(len(b))
    ix = np.r_[i, len(i) + j]
    test = select(q[i], a[::-1], b[j], sd[i], *(c[np.ix_(ix, ix)] for c in laws), rng)
    np.testing.assert_array_equal(j[test[1:]], order[1:])
    # Geometrically tied sources use the original ordering.
    same = np.zeros_like(b)
    for f in (True, False):
        np.testing.assert_array_equal(
            nearest(q, a, same, count=5, cover=f), np.arange(5)
        )


def test_not_submodular():
    # q is uncorrelated with a but shares variation with b; a helps given b.
    C = np.array([[1, 0, 0.5], [0, 1, 0.6], [0.5, 0.6, 1]])
    np.linalg.cholesky(C)
    s = np.ones(1)
    a = gain(C, s, [0])
    after = gain(C, s, [1, 0]) - gain(C, s, [1])
    assert a == 0 and np.isclose(after, 0.140625)


def test_decoder_uses_only_paid_reports():
    args, rng = setup(57)
    q, _, b, sd, _, _, field = args
    n, m = len(sd), len(b)
    ranks = select(*args, rng)
    obs = rng.normal(size=m)
    mu = rng.normal(size=n)
    mean = rng.normal(size=m)
    scale = rng.uniform(0.2, 4, size=m)
    actual = decode(mu, sd, field, ranks, obs, mean, scale)
    for j, rank in enumerate(ranks):
        for h, k in enumerate(BUDGET):
            selected = rank[:k]
            altered = np.full_like(obs, 1e6)
            altered[selected] = obs[selected]
            rerun = decode(mu, sd, field, ranks, altered, mean, scale)
            np.testing.assert_array_equal(rerun[j, h], actual[j, h])
            ix = n + selected
            V = field[np.ix_(ix, ix)] * np.outer(scale[selected], scale[selected])
            P = field[:n, ix] * np.outer(sd, scale[selected])
            W = np.linalg.solve(V, P.T)
            y = mu + W.T @ (obs[selected] - mean[selected])
            d = np.sqrt(sd**2 - np.diag(P @ W))
            np.testing.assert_allclose(y, actual[j, h, 0], atol=1e-10)
            np.testing.assert_allclose(d, actual[j, h, 1], atol=1e-10)
            np.testing.assert_allclose(
                np.sum(sd**2 - d**2), gain(field, sd, selected), atol=1e-10
            )
    assert np.max(np.diff(actual[:, :, 1], axis=1)) < 1e-12


def test_macro_and_pooled_mask(monkeypatch):
    import acquisition_scores as s
    import pandas as pd

    rng = np.random.default_rng(2234)
    y = rng.normal(size=(250, 8, 7))
    y[:150, 1] = np.nan
    y[:50, 2] = np.nan
    y[10:50, 5] = np.nan
    y[::3, 3] = np.nan
    ix = np.arange(0, len(y), 2)
    raw = dict(q=rng.normal(size=(y.shape[1], 8)), ts=12 * np.arange(len(y)))
    monkeypatch.setattr(s.thinning, "sample", lambda raw: (ix, None, None))
    tags = list(s.ALL) + [f"{a}_{k}" for a in LABELS for k in BUDGET]
    cases = {
        k: np.stack([rng.normal(size=y[ix].shape[:2]), np.ones(y[ix].shape[:2])])
        for k in tags
    }
    fits, tab = s.analyse(raw, y, lambda name, seed: cases.items(), draws=77)
    valid = y[ix, :, 0].copy()
    valid[:, 1] = np.nan
    assert len(fits) == 16 * len(cases) and tab.sites.eq(7).all()
    assert tab.sim_hi.notna().sum() == 12
    for k, v in cases.items():
        err = valid - v[0]
        ms = np.nanmean(err**2)
        station = np.nanmean(np.sqrt(pd.DataFrame(err**2).mean(0).to_numpy()))
        a = tab[tab.method == k]
        np.testing.assert_allclose(a[a.metric == "mse"].estimate, ms)
        np.testing.assert_allclose(a[a.metric == "rmse"].estimate, station)
    pair = tab[tab.name == "spread:field-cover_8:mse"]
    x = (valid - cases["field_8"][0]) ** 2
    z = (valid - cases["cover_8"][0]) ** 2
    np.testing.assert_allclose(pair.estimate.item(), np.nanmean(x - z))
