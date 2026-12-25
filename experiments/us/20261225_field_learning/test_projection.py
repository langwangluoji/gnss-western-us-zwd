"""Numerical checks of geometry allocation, weighting and fixed marginal traces."""

from itertools import permutations
import numpy as np
import pytest

from projection_scores import compact, evaluate, support, LAWS
from spatial_projection import (
    GROUPS,
    NAMES,
    check_sum,
    energy,
    operators,
    select_pairs,
    trace_scores,
)


def test_basis_and_constant_invariance():
    rng = np.random.default_rng(25)
    q = rng.normal(size=(55, 8))
    a, ranks = operators(q)
    assert ranks == [1, 3, 2, 4, 6, 8, 7, 9]
    assert np.linalg.eigvalsh(a).min() > -1e-12
    np.testing.assert_allclose(a, a.transpose(0, 2, 1), atol=1e-14)
    np.testing.assert_allclose(a[:5].sum(0), np.eye(len(q)), atol=1e-14)
    np.testing.assert_allclose(a[1:6].sum(2), 0, atol=1e-13)
    np.testing.assert_allclose(a[[0, 6]].sum(2), 1, atol=1e-13)
    perm = rng.permutation(len(q))
    rotated = q[perm].copy()
    for cols in GROUPS:
        r, _ = np.linalg.qr(rng.normal(size=(len(cols), len(cols))))
        rotated[:, cols] = rotated[:, cols] @ r
    b, _ = operators(rotated * rng.uniform(0.1, 7, 8) + rng.normal(size=8))
    np.testing.assert_allclose(a[:, perm][:, :, perm], b, atol=1e-13)


def test_rank_loss_shared_credit_and_least_squares():
    rng = np.random.default_rng(11)
    x = rng.normal(size=33)
    q = np.full((len(x), 8), 0.126)
    q[:, 0], q[:, 2] = x, x * 3 - 11
    q[:, 3] = rng.normal(size=len(x))
    a, ranks = operators(q)
    assert ranks[-1] == 3
    np.testing.assert_allclose(a[1], a[2], atol=1e-13)
    assert np.linalg.eigvalsh(a).min() > -1e-12
    y = rng.normal(size=(len(x), 2))
    mu = rng.normal(size=(4, len(x), 2))
    scores = energy(a, y, mu)
    check_sum(scores)
    for p, value in zip(mu, scores):
        err = y - p
        np.testing.assert_allclose(value[:, 2, 0], err.mean(0) ** 2)
        np.testing.assert_allclose(value[:, 2, 5], err.var(0))
        np.testing.assert_allclose(value[:, 2, 6], np.mean(err**2, 0))
        avg = np.zeros((2, 3))
        for order in permutations(range(3)):
            z = np.ones((len(q), 1))
            prev = err.var(0)
            for i in order:
                z = np.column_stack([z, q[:, GROUPS[i]]])
                residual = err - z @ np.linalg.lstsq(z, err, rcond=1e-10)[0]
                v = np.mean(residual**2, axis=0)
                avg[:, i] += (prev - v) / 6
                prev = v
            np.testing.assert_allclose(value[:, 2, 4], prev)
        np.testing.assert_allclose(value[:, 2, 1:4], avg, atol=1e-13)
        np.testing.assert_allclose(value[:, 0], value[:, 1:].sum(1), atol=1e-13)


def test_trace_against_dense():
    rng = np.random.default_rng(17)
    n = 29
    ids = np.sort(rng.choice(n, 20, replace=False))
    a, _ = operators(rng.normal(size=(len(ids), 8)))
    s = rng.uniform(1, 20, (len(ids), 2))
    z = rng.normal(size=(2, 4, n, 8))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    cor = z @ z.swapaxes(-1, -2)
    i, j = np.triu_indices(n, 1)
    u, v, ix = select_pairs(ids, n)
    val = trace_scores(a, s, cor[..., i, j][..., ix], u, v)
    check_sum(val)
    for h in range(2):
        for k in range(5):
            c = np.eye(len(ids)) if k == 0 else cor[h, k - 1][np.ix_(ids, ids)]
            cov = c * np.outer(s[:, h], s[:, h])
            target = np.trace(a @ cov, axis1=1, axis2=2) / len(ids)
            np.testing.assert_allclose(val[k, h], target, atol=1e-13)
            np.testing.assert_allclose(val[k, h, 0], cov.mean())
    with pytest.raises(ValueError):
        select_pairs(ids[::-1], n)


def test_bootstrap_axes_mask_and_member_weights():
    rng = np.random.default_rng(42)
    ts = np.arange(28) * 24 * 3
    q = rng.normal(size=(19, 8))
    y = rng.normal(size=(len(ts), len(q), 7))
    y[0, :10, 4] = np.nan
    y[1:7, 3, 1] = np.nan
    y[:21, 7, 5] = np.nan
    idx, ok = support(y, 10)
    assert len(idx) == 27 and idx[0] == 1 and not ok[:, 7].any()
    members = {}
    for seed in (17, 42):
        members["continued", seed, "new"] = rng.normal(size=(len(ts), len(q), 2))
    sizes = (len(ts), 2, len(LAWS) - 1, len(q) * (len(q) - 1) // 2)
    cov = (
        [np.full((len(ts), len(q), 2), j) for j in (1.0, 2.0)],
        [np.full(sizes, c) for c in (0.25, 0.6)],
        list(range(len(LAWS) - 1)),
    )
    bundle = evaluate(ts, q, y, members, cov, 10)
    frames, info = compact(ts, q, bundle, draws=144)
    assert info["retained"] == 27
    expected = []
    for pred in members.values():
        for k, t in enumerate(idx):
            err = pred[t, ok[k], 1] - y[t, ok[k], 6]
            expected.append([np.mean(err) ** 2, np.var(err), np.mean(err**2)])
    df = frames["loss"]
    observed = df[df.lead == 6].set_index("direction")
    np.testing.assert_allclose(
        observed.loc[["mean", "contrast", "all"], "estimate"], np.mean(expected, axis=0)
    )
    trace = frames["covariance"]
    take = trace[
        (trace.metric == "predicted_error_energy") & (trace.direction == "all")
    ]
    assert len(take) == 2 * len(LAWS)
    np.testing.assert_allclose(take.estimate, 2.5)
    assert len(df) == 2 * len(NAMES)
