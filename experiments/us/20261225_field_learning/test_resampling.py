"""Independent literal resampling and explicit contrast checks."""

import numpy as np
import pandas as pd
from resampling import (
    Blocks,
    Macro,
    differences,
    simple_effects,
    factorial,
    stats,
    endpoints,
    FACTORIAL,
)


def test_macro_by_direct_replication():
    rng = np.random.default_rng(133)
    ts = 24 * np.arange(85) + 17
    q = rng.uniform(-1, 1, (14, 8))
    q[1, :2] = q[0, :2]
    blocks = Blocks(ts, q, draws=45)
    x = rng.normal(0, 1, (85, 14, 7))
    x[rng.random(x.shape) < 0.43] = np.nan
    x[7:, 0, 1] = np.nan
    x[:, 4, 6] = np.nan
    # Some station-leads are eligible but empty for particular replicates.
    x[:, 9, 2] = np.nan
    x[:13, 9, 2] = np.linspace(5, 9, 13)
    regions = [np.ones(len(q), bool), q[:, 1] > 0]
    obj = Macro(blocks, np.isfinite(x), 10)
    res = obj.evaluate(x, regions)
    for draw in range(46):
        take = np.repeat(np.arange(len(x)), blocks.B[draw, blocks.t].astype(int))
        for mode in (0, 1):
            weight = blocks.station[draw] if mode == 0 else np.ones(14)
            for ir, reg in enumerate(regions):
                stations = np.repeat(np.arange(14), weight.astype(int) * reg)
                chosen = x[take][:, stations]
                values = []
                for k in range(7):
                    r = []
                    for col, station in enumerate(stations):
                        v = chosen[:, col, k]
                        if (
                            np.isfinite(v).any()
                            and np.isfinite(x[:, station, k]).sum() >= 10
                        ):
                            r.append(np.sqrt(np.nanmean(v**2)))
                    values.append(np.mean(r) if r else np.nan)
                np.testing.assert_allclose(
                    res[draw, mode, ir],
                    endpoints(np.array(values)),
                    atol=1e-11,
                    equal_nan=True,
                )
    np.testing.assert_allclose(blocks.series(np.arange(85), np.ones(85))[0], 42)
    assert len(blocks.time) == 7


def test_factoring_by_synthetic_surface():
    out = {}
    for key in FACTORIAL:
        a, b, c = 2 * np.array(list(map(int, key))) - 1
        out[key] = (
            100
            + 3 * a
            + 4 * b
            - 7 * c
            + 1.5 * a * b
            - 3.5 * b * c
            + 4 * a * c
            + 2 * a * b * c
        )
    assert differences(out) == dict(
        G=6.0, Q=8.0, H=-14.0, GQ=6.0, GH=16.0, QH=-14.0, GQH=16.0
    )
    assert len(set(simple_effects())) == 12
    assert all(abs(sum(weights.values())) < 1e-9 for weights in factorial().values())


def test_simultaneous_quantiles():
    y = np.random.default_rng(716).normal(size=(5001, 4))
    y[0] = np.array([1, 1.1, 0.2, -1])
    f = pd.DataFrame(y, columns=list("ABCD"))
    z = stats(f, ["D", "B", "A"]).set_index("name")
    st = y[1:].std(0, ddof=1)
    c = np.quantile(np.max(np.abs(((y[1:] - y[0]) / st)[:, [0, 1, 3]]), axis=1), 0.95)
    np.testing.assert_allclose(
        z.loc[list("ABD"), "sim_hi"].values, y[0, [0, 1, 3]] + st[[0, 1, 3]] * c
    )
    assert np.isnan(z.loc["C", "sim_hi"])


def test_pair_sampling_counts():
    q = np.array([[0.0, 0], [0.05, 0.05], [0.2, 0.1], [0.6, 0.7]])
    plan = Blocks(np.arange(105), q, draws=100)
    i, j = np.triu_indices(len(q), 1)
    boot, order = plan.pair_weights(q, i, j, "endpoints")
    for k, (a, b) in enumerate(zip(i, j)):
        target = plan.station[:, a].copy()
        if plan.s[a] != plan.s[b]:
            target *= plan.station[:, b]
        np.testing.assert_array_equal(boot[:, order[k]], target)
    first, labels = plan.pair_weights(q, i, j, "midpoint")
    second, swap = plan.pair_weights(q, j, i, "midpoint")
    np.testing.assert_array_equal(first[:, labels], second[:, swap])
