"""Geometry, masking and paired bootstrap tests without any real target records."""

import numpy as np
from scipy.spatial.distance import cdist
from thinning import sample, filtered, order, TYPES, SIZES, N
from thin_scores import METHODS, BASIC, collect, comparisons
from resampling import Blocks, Macro


def test_spread_and_ties():
    x = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 0.0])[:, None]
    distance = cdist(x, x)
    p = np.array([0, 4, 1, 3, 5, 2])
    idx = order(distance, p)
    np.testing.assert_array_equal(idx, [0, 4, 3, 1, 2, 5])
    for j in range(1, len(idx)):
        assert distance[idx[j], idx[:j]].min() == distance[:, idx[:j]].min(1).max()


def test_missing_entire_histories():
    rng = np.random.default_rng(827)
    g = rng.normal(size=(182, 8))
    z = rng.normal(size=(2676 + 376, 182))
    ts = 336 + np.arange(2676)
    # Retain a complete, sorted calendar but omit one chosen day for all layouts.
    days = np.arange(669)
    ts = (24 * days[:, None] + days[:, None] % 6 + np.arange(0, 24, 6)).ravel() + 336
    z = np.broadcast_to(z[0], (ts[-1] + 1, 182)).copy()
    z[ts[:4]] = np.nan
    data = dict(z=z, ts=ts, g=g, q=g[:13], start=0)
    ix, layouts, fail = sample(data)
    assert len(ix) == 668 and len(layouts) == 16 and (fail == 1).all()
    for rule in TYPES:
        for j in range(N):
            a, b = [layouts[f"{rule}_{v}_{j}"] for v in SIZES]
            assert a.sum() == 48 and b.sum() == 96 and np.all(a <= b)
    state = filtered(data, ix, a)
    assert not np.isfinite(state["z"][:, ~a]).any()
    np.testing.assert_equal(data["z"][:, a], state["z"][:, a])


def test_paired_seed_risk_and_interaction():
    rng = np.random.default_rng(246)
    y = rng.normal(size=(144, 9, 7))
    y[::2, 1] = np.nan
    q = rng.normal(size=(9, 8))
    b = Blocks(24 * np.arange(144), q, draws=31)
    m = Macro(b, np.isfinite(y), 30)
    models = []
    for tag in METHODS:
        for seed in [0] if tag in BASIC else [17, 42]:
            v = 1 if seed == 17 else -3
            pred = np.nan_to_num(y) + v
            sd = np.ones_like(y) if tag == "continued" else None
            models.append((tag, seed, pred, sd))
    bank, rows, ci = collect("test", None, y, m, models)
    assert len(ci) == 14 and len(rows) == 10
    for model, score in bank.items():
        np.testing.assert_allclose(score, 3 if model in BASIC else 2)
    group = {"full": bank}
    for rule in TYPES:
        for k in SIZES:
            group[f"{rule}_{k}"] = {
                t: v + (1 if t == "111" and k == 48 else 0) for t, v in bank.items()
            }
    a, f = comparisons(group)
    assert len(f) == 4
    for key in f:
        np.testing.assert_allclose(a[key], 1)
    np.testing.assert_allclose(a["spread-random_48:111"], 0)
