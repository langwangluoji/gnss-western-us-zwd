"""Public recomputation and independent tests of both decompositions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scales import centred, terms, SPATIAL

HERE = Path(__file__).resolve().parent


def synthetic():
    rng = np.random.default_rng(859)
    x = rng.normal(size=(60, 18))
    groups = np.repeat(np.arange(3), [6, 22, 32])
    y = centred(x, groups, np.bincount(groups))
    for k in range(3):
        ids = groups == k
        np.testing.assert_allclose(y[ids], x[ids] - x[ids].mean(0))
    v = terms(y)
    for i in range(len(x)):
        z = y[i, :16].reshape(4, 4)
        effects = []
        for a, b, c, d in z.T:
            effects.append(
                [
                    a * a - b * b,
                    c * c - d * d,
                    2 * (b - a) * (c - a),
                    d * d - (b + c - a) ** 2,
                ]
            )
        np.testing.assert_allclose(v[i, 1:5], np.mean(effects, axis=0), atol=1e-12)
        u = z[1] - z[0]
        w = z[2] - z[0]
        np.testing.assert_allclose(v[i, 7], np.dot(u, w[[1, 0, 3, 2]]) / 4)
    vectors = rng.normal(size=(5, 90))
    a, b, c, d, e = vectors
    np.testing.assert_allclose(
        ((a - b) - (c - d)) ** 2,
        (a - c) ** 2 + (b - d) ** 2 - 2 * (a - c) * (b - d),
        atol=1e-13,
    )
    np.testing.assert_allclose((a + e) - (b + e), a - b, atol=1e-13)


def check():
    table = pd.read_csv(HERE / "scales.csv").set_index(["lead", "band", "metric"])
    fits = (
        pd.read_csv(SPATIAL / "fits.csv")
        .query("panel=='pair_month'")
        .set_index(["lead", "band", "model", "seed"])
    )
    blocks = pd.read_csv(HERE / "blocks.csv")
    assert len(table) == 16 * 13 and table.index.is_unique
    assert len(blocks) == 16 * 48
    rng = np.random.default_rng(25122026)
    weights = np.vstack([np.ones(48), rng.multinomial(48, np.full(48, 1 / 48), 4096)])
    rmse = []
    for (h, b), r in blocks.groupby(["lead", "band"], sort=False):
        np.testing.assert_array_equal(r.block, np.arange(48))
        sums = weights @ r.iloc[:, 3:].values
        counts = sums[:, 0]
        _, off, on, align, joint, g2, q2, cross, g17, g42, a17, a42, p, c = (
            sums / counts[:, None]
        ).T
        graph, att = np.stack([g17, g42]), np.stack([a17, a42])
        for model, loss in [("111", graph), ("attention", att)]:
            for k, s in enumerate([17, 42]):
                np.testing.assert_allclose(
                    loss[k, 0], fits.loc[(h, b, model, s), "rmse_mm"] ** 2
                )
        delta = (np.sqrt(graph) - np.sqrt(att)).mean(0)
        rmse.append(delta)
        mse = (graph - att).mean(0)
        np.testing.assert_allclose(mse, p - c, atol=1e-9)
        np.testing.assert_allclose(off - on, align + joint, atol=1e-9)
        for name, v in dict(
            gain_without=off,
            gain_with=on,
            interaction=align + joint,
            alignment=align,
            joint=joint,
            energy_g=g2,
            energy_q=q2,
            cross=cross,
            cos_cross=cross / np.sqrt(g2 * q2),
            endpoint_sum=p,
            twice_cov=c,
            delta_mse=mse,
            delta_rmse=delta,
        ).items():
            line = table.loc[(h, b, name)]
            assert int(line.records) == int(counts[0])
            np.testing.assert_allclose(
                line[["estimate", "lo", "hi"]],
                [v[0], *np.quantile(v[1:], [0.025, 0.975])],
                atol=1e-9,
            )
    d = np.stack(rmse)
    se = d[:, 1:].std(axis=1, ddof=1)
    cutoff = np.quantile(np.abs((d[:, 1:] - d[:, :1]) / se[:, None]).max(axis=0), 0.95)
    np.testing.assert_allclose(
        cutoff, json.loads((HERE / "checks.json").read_bytes())["max_t_critical"]
    )
    rows = table.xs("delta_rmse", level=2)
    np.testing.assert_allclose(rows.sim_lo, d[:, 0] - se * cutoff, atol=1e-9)
    np.testing.assert_allclose(rows.sim_hi, d[:, 0] + se * cutoff, atol=1e-9)
    print(
        "Verified 208 estimates and intervals, 16 simultaneous comparisons, two identities and both fits"
    )


if __name__ == "__main__":
    synthetic()
    check()
