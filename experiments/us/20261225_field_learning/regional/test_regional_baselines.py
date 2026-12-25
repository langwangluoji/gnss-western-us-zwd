import numpy as np
from frames import REGIONS, positions, folds, timeline, FIRST, STOP, labels
from local_kriging import parameters, select_residuals
from wide import sweep, menu, candidates, ordinary, raw
from geostatistics import solve


def test_kriging():
    rng = np.random.default_rng(951)
    g = rng.normal(size=(35, 8)) * 0.2
    q = rng.normal(size=(5, 8)) * 0.15
    g[-1, :2] = g[2, :2]
    x = rng.uniform(0, 180, size=(19, 35))
    x[1::2, 4:9] = np.nan
    x[1, -1] = np.nan
    first = parameters(g, q, x)
    original = solve(g, q, x)[0]
    np.testing.assert_allclose(first[..., 29], original["kriging"], atol=1e-8)
    full = sweep(g, q, x, menu())
    assert full.shape[-1] == len(candidates()) == 604
    np.testing.assert_allclose(first, full[..., :60], atol=1e-8)
    shift = sweep(g, q, x + 200.0, [("power", 1.2, 0.04, (np.inf,))])
    base = sweep(g, q, x, [("power", 1.2, 0.04, (np.inf,))])
    np.testing.assert_allclose(shift - base, 200.0, atol=1e-10)
    c = sweep(g, q, x, [("matern32", 250, 0.01, (2.2, np.inf))])
    assert (c[..., 0] != c[..., 1]).any()


def test_variogram_formula():
    rng = np.random.default_rng(622)
    v = rng.normal(size=(24, 2)) * 240
    dst = np.linalg.norm(v, axis=-1)
    d = np.linalg.norm(v[:, None] - v[None], axis=-1)
    # Independent kriging weights in the covariance formulation with a nugget.
    t = np.sqrt(3) * d / 400
    t0 = np.sqrt(3) * dst / 400
    variance = 0.04 * raw(100.0, "matern32", 400)
    sys = np.ones((25, 25))
    sys[-1, -1] = 0
    sys[:24, :24] = (1 + t) * np.exp(-t) + variance * np.eye(24)
    solution = np.linalg.solve(sys, np.r_[(1 + t0) * np.exp(-t0), 1])[:24]
    weight = ordinary(dst[None], d[None], "matern32", 400, 0.04)
    np.testing.assert_allclose(solution, weight[0], rtol=1.0e-10)


def test_fold_identity():
    allsites = set()
    for r in REGIONS:
        src, tg = positions(r)
        group = folds(r)
        assert max(np.bincount(group)) == min(np.bincount(group)) == len(src) // 8
        assert set(src.station).isdisjoint(tg.station)
        assert not (set(src.station) | set(tg.station)) & allsites
        allsites |= set(src.station) | set(tg.station)
    assert len(allsites) == 1056
    assert max(timeline("2021")) + 6 < FIRST
    x = timeline("2022-25")
    assert min(x) == FIRST and len(x) == 1461 and x.max() < STOP
    y = np.arange(72).reshape(24, 3)
    z = labels(y, np.array([0, 20]), 0)
    assert z.shape == (2, 3, 7)
    np.testing.assert_array_equal(z[1, :, :4], y[20:].T)
    assert not np.isfinite(z[1, :, 4:]).any()


def test_station_average():
    y = np.ones((100, 3))
    y[:40, 1] = np.nan
    y[:41, 2] = np.nan
    pred = np.stack([y + np.arange(3)[None], y - 3], -1)
    errors, n, records = select_residuals(pred, y)
    np.testing.assert_allclose(errors, [0.5, 3.0])
    assert n == 2 and records == 160
