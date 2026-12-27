"""Verify intervals from released block sums. Add --local for direct triplet loops."""

import argparse
import numpy as np
import pandas as pd

from triplets import HERE, SOURCE, FITS, blocks, load_inputs


def direct(ts, xy, x, h):
    """Independent check: centre each station's error before differencing."""
    err = x[..., 1:5] - x[..., :1]
    month = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
    rows = [np.flatnonzero(month == v) for v in np.unique(month)]
    labels, _ = blocks(ts)
    result = np.zeros((48, 9))
    support = np.zeros(2, int)
    for i, point in enumerate(xy):
        d = np.linalg.norm(xy - point, axis=1) * 1000
        for j in np.flatnonzero((d > 0) & (d <= 25)):
            loss = np.zeros((len(ts), 2, 4))
            n = np.zeros(len(ts), int)
            for k in np.flatnonzero((d > 150) & (d <= 300)):
                common = np.isfinite(err[:, [i, j, k], 0]).all(1)
                for month_idx in rows:
                    t = month_idx[common[month_idx]]
                    if len(t) < 6:
                        continue
                    e = err[t][:, [i, j, k]]
                    e -= e.mean(0)
                    loss[t] += (e[:, :1] - e[:, 1:]) ** 2
                    n[t] += 1
                    support += [1, len(t)]
            keep = n > 0
            z = loss[keep] / n[keep, None, None]
            np.add.at(
                result, labels[keep], np.column_stack((np.ones(len(z)), z.reshape(-1, 8)))
            )
    return result, support


def verify(local=False):
    sums, scores, fits, support = [
        pd.read_csv(HERE / (name + ".csv"))
        for name in ("block_sums", "scores", "fits", "support")
    ]
    prior = pd.read_csv(SOURCE / "scores.csv").query(
        "panel=='pair_month' and band=='km0_25' and model=='111'"
    )
    if local:
        ts, xy, values = load_inputs()
    weights = np.vstack(
        (
            np.ones(48),
            np.random.default_rng(25122026).multinomial(48, np.full(48, 1 / 48), 4096),
        )
    )
    assert [len(x) for x in (sums, scores, fits, support)] == [96, 20, 16, 2]
    for h in (0, 6):
        table = sums[sums.lead == h]
        np.testing.assert_array_equal(table.block, np.arange(48))
        totals = table.iloc[:, 2:].to_numpy()
        (row,) = support[support.lead == h].itertuples()
        (old,) = prior[prior.lead == h].itertuples()
        assert totals[:, 0].sum() == row.directed_pair_issues == 2 * old.records - 2
        assert (
            row.anchors == old.sites
            and row.directed_pairs == 2 * old.pairs == 2 * row.near_pairs
        )
        if local:
            independent, counts = direct(ts, xy, values[:, :, h // 6], h)
            np.testing.assert_allclose(independent, totals, rtol=1e-11, atol=1e-8)
            np.testing.assert_array_equal(counts, [row.triple_months, row.triple_issues])
        panel = scores[scores.lead == h].set_index(["distance", "metric"])[
            ["estimate", "lo", "hi"]
        ]

        def check(d, m, v):
            np.testing.assert_allclose(
                panel.loc[(d, m)].values,
                [v[0], *np.percentile(v[1:], [2.5, 97.5])],
                rtol=0,
                atol=1e-9,
            )

        differences = []
        for d in ("near", "far"):
            perfit = []
            for model, seed in FITS[:4]:
                col = table[f"{d}_{model}_{seed}"].values
                v = np.sqrt((weights @ col) / (weights @ table.cases.values))
                f = fits[
                    (fits.lead == h)
                    & (fits.distance == d)
                    & (fits.model == model)
                    & (fits.seed == seed)
                ]
                np.testing.assert_allclose(v[0], f.rmse_mm.item(), rtol=0, atol=1e-9)
                perfit.append(v)
            g, a = np.mean(perfit[:2], axis=0), np.mean(perfit[2:], axis=0)
            check(d, "graph_mm", g)
            check(d, "attention_mm", a)
            check(d, "delta_mm", g - a)
            check(d, "relative", g / a - 1)
            differences.append((g - a, g / a - 1))
        for k, m in enumerate(("delta_mm", "relative")):
            check("near_minus_far", m, differences[0][k] - differences[1][k])
    print(
        "Checked support, 16 fit RMSEs and 20 estimates and intervals. Local validation:", local
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", action="store_true")
    verify(cli.parse_args().local)
