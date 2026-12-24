"""Finite-sample properties, independent of archived model outputs."""

import numpy as np
import pandas as pd
from rooted import components, identity, replicates, center, PARTS, same_dates


def test_mask_denominator_and_exact_identity():
    rng = np.random.default_rng(552)
    base = rng.uniform(20, 180, size=(115, 8, 90))
    pred = base + rng.normal(0, 10, size=base.shape)
    obs = base + rng.normal(0, 25, size=base.shape)
    obs[rng.uniform(size=obs.shape) < 0.08] = np.nan
    obs[0, 0, :7] = np.nan
    obs[:, 1, :] = np.nan
    for n in (30, 90):
        mask = np.isfinite(obs[..., :n])
        keep = mask.sum(-1) >= 0.8 * n
        v, _ = components(obs, base, pred, keep, 7, n)
        result = identity(v, keep)
        if n == 90 and keep[0, 0]:
            assert np.isclose(v[0, 0, 0], 0) and np.isclose(v[0, 0, -2], 0)

        def calc(y):
            per = []
            for j in range(len(y[0])):
                io = np.flatnonzero(keep[:, j])
                if not len(io):
                    continue
                diffs = []
                for i in io:
                    good = np.flatnonzero(mask[i, j])
                    diffs.append(obs[i, j, good].mean() - y[i, j, good].mean())
                per.append(np.sqrt(np.mean(np.square(diffs))))
            return np.mean(per)

        x = base.copy()
        x[..., :7] = pred[..., :7]
        expected = [calc(t) for t in (base, pred, x)]
        np.testing.assert_allclose(
            [result[k] for k in ["baseline_rmse", "model_rmse", "front_only_rmse"]],
            expected,
            atol=1.0e-9,
        )
        np.testing.assert_allclose(
            result["later_added"], expected[2] - expected[1], atol=1.0e-9
        )
        w = rng.multinomial(115, np.ones(115) / 115, size=40)
        d = replicates(v, keep, w)
        for i, m in enumerate(w):
            a = identity(np.repeat(v, m, axis=0), np.repeat(keep, m, axis=0))
            np.testing.assert_allclose(d[i], [a[k] for k in PARTS], atol=1.0e-9)


def test_cross_only_and_constant_removal():
    x = np.zeros((10, 2, 6))
    k = np.ones((10, 2), bool)
    assert identity(x, k)["early_cross"] == 0.0
    x[:, :, 0] = 1.0
    x[:, :, 4] = 2.0
    x[:, :, 1] = 4.0
    v = identity(x, k)
    np.testing.assert_allclose(
        [v["early_self"], v["early_cross"], v["later_added"], v["total"]],
        [0.0, 2.0, 0.0, 2.0],
    )
    parts = []
    for year in range(2020, 2023):
        dates = same_dates(pd.date_range(f"{year}-01-01", periods=10), 7, 90)
        parts.append((x, k, dates))
    for a, b in center(parts):
        if a[1].any():
            assert identity(*a)["total"] == 2.0
            assert identity(*b)["total"] == 0.0


def test_symmetric_and_sequential_allocation():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(13, 5, 6))
    mask = rng.integers(0, 2, size=(13, 5)).astype(bool)
    a = identity(x, mask)
    x[..., [4, 5]] = x[..., [5, 4]]
    b = identity(x, mask)
    np.testing.assert_allclose(a["symmetric_first"], b["symmetric_later"])
    np.testing.assert_allclose(
        a["total"], a["early_self"] + a["early_cross"] + a["later_added"]
    )
