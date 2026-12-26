"""Check the local-direction Gaussian scores in the original delay coordinates."""

import numpy as np
from test_local_direction import example
import local_direction as loc
from local_direction_scores import compare, intervals
from spectral_scores import METRICS, Q90
from resampling import Blocks
from scipy.stats import norm


def test_density_and_aggregate_after_temporal_transform():
    q, u, b, w, x, S = example(n=12)
    n = len(q)
    rng = np.random.default_rng(785)
    v = rng.normal(size=(n, 2, 2, 2)) * 20
    z = rng.normal(size=(7, n, 2))
    jac = np.empty((7, 2))
    error = np.empty((2, 2))
    c = np.zeros((7, n, 2))
    c[6, :, 0] = 1 / n
    c[1:, :, 1] = 1 / (6 * n)
    c = c.reshape(7 * n, 2)
    weights = np.empty((7 * n, 2, 2))
    true = []
    for seed in (0, 1):
        M = np.zeros((7, n, 7, n))
        L = np.tril(rng.normal(size=(n, 7, 7)))
        L[:, np.arange(7), np.arange(7)] = rng.uniform(1, 20, size=(n, 7))
        M[:, np.arange(n), :, np.arange(n)] = L
        M = M.reshape(7 * n, 7 * n)
        jac[:, seed] = np.log(np.diag(M).reshape(7, n)).mean(1)
        weights[:, :, seed] = M.T @ c
        e = M @ z[:, :, seed].ravel()
        error[:, seed] = c.T @ e
        law = loc.local_blocks(
            S, loc.components(q, w), u, loc.feature(v[:, 0, :, seed])
        )
        cov = M @ law.matrix(x) @ M.T
        sign, ld = np.linalg.slogdet(cov)
        assert sign > 0
        nll = 0.5 * (np.log(2 * np.pi) + (ld + e @ np.linalg.solve(cov, e)) / len(e))
        sd = np.sqrt(np.diag(c.T @ cov @ c))
        err = error[:, seed]
        h = err / sd
        crps = sd * (h * (2 * norm.cdf(h) - 1) + 2 * norm.pdf(h) - 1 / np.sqrt(np.pi))
        actual = np.stack(
            [err**2, sd**2, (abs(h) <= Q90).astype(float), 2 * sd * Q90, crps], axis=-1
        )
        true.append(np.r_[nll, actual.flatten()])
    original = {"state": x, "full": np.column_stack([x, np.zeros(21)])}
    val = compare(q, S, z, jac, u, v, x, w, original, weights, error)
    y = val[loc.MODELS.index("local")]
    np.testing.assert_allclose(y[:, [0, *range(10, 20)]], true, atol=1e-9)
    np.testing.assert_allclose(y, val[loc.MODELS.index("transfer")], atol=1e-11)


def test_same_time_draws_all_scores():
    rng = np.random.default_rng(847)
    n = 201
    t = np.arange(n) * 24
    block = Blocks(t, rng.uniform(size=(10, 2)), draws=400)
    mask = rng.random(n) > 0.2
    raw = rng.normal(size=(n, len(loc.MODELS), 2, len(METRICS)))
    raw[~mask] = 0
    scores, members = intervals(block, raw, mask)
    assert len(members) == 14 and len(scores) == len(METRICS) * 13
    assert set(scores[scores.sim_lo.notna()].name) == set(loc.FAMILY)
    for k, metric in enumerate(METRICS):
        summary = scores[scores.metric == metric].set_index("name")
        m = raw[mask, :, :, k].mean(axis=(0, 2))
        expected = dict(zip(loc.MODELS, m))
        for tag in loc.FAMILY:
            left, right = tag.split("-")
            expected[tag] = expected[left] - expected[right]
        np.testing.assert_allclose(
            summary.loc[list(expected), "estimate"].to_numpy(),
            list(expected.values()),
            atol=2e-12,
        )
