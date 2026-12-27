"""Compare near and distant increments on identical triple-month samples."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261228_spatial_increments"
sys.path.insert(0, str(SOURCE))
from analyze import FITS, blocks, load_inputs  # noqa: E402


def month_cases(data, i, j, far):
    """Yield one loss vector per supported directed near pair and issue."""
    live = np.isfinite(data[..., 0])
    common = (live[:, i] & live[:, j])[:, None] & live[:, far]
    common &= common.sum(0) >= 6
    t, k = np.nonzero(common)
    if not len(t):
        return None
    # [triplet-time, near/far, observed + 4 fits]; each k has its own common mean.
    x = data[t, i, None, :] - np.stack([data[t, j], data[t, far[k]]], axis=1)
    sums = np.zeros((len(far), 2, 5))
    np.add.at(sums, k, x)
    n = common.sum(0)
    centred = x - sums[k] / n[k, None, None]
    squared = (centred[..., 1:] - centred[..., :1]) ** 2
    # Divide both sums by the same number of available distant partners.
    idx, starts, counts = np.unique(t, return_index=True, return_counts=True)
    per_case = np.add.reduceat(squared, starts, axis=0) / counts[:, None, None]
    return idx, per_case, n


def accumulate(ts, xy, data, h, block):
    dist = cdist(xy, xy) * 1000
    u, v = np.nonzero((dist > 0) & (dist <= 25))
    months = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
    groups = [np.flatnonzero(months == m) for m in np.unique(months)]
    totals = np.zeros((block.max() + 1, 9))
    supported = set()
    pairs = set()
    triple_months = 0
    triple_times = 0
    for i, j in zip(u, v):
        far = np.flatnonzero((dist[i] > 150) & (dist[i] <= 300))
        for times in groups:
            result = month_cases(data[times], i, j, far)
            if result is None:
                continue
            idx, loss, n = result
            np.add.at(
                totals,
                block[times[idx]],
                np.column_stack([np.ones(len(idx)), loss.reshape(-1, 8)]),
            )
            pairs.add((i, j))
            supported.update((i, j, k) for k in far[n > 0])
            triple_months += int(np.count_nonzero(n))
            triple_times += int(n.sum())
    coverage = dict(
        lead=h,
        anchors=len({i for i, j in pairs}),
        directed_pairs=len(pairs),
        near_pairs=len({tuple(sorted(p)) for p in pairs}),
        far_sites=len({k for i, j, k in supported}),
        triples=len(supported),
        triple_months=triple_months,
        triple_issues=triple_times,
        directed_pair_issues=int(totals[:, 0].sum()),
    )
    return totals, coverage


def evaluate(totals, weights):
    # [draw, distance, model, seed]. The first row gives the observed statistic.
    summed = weights @ totals
    assert (summed[:, 0] > 0).all()
    fits = np.sqrt(summed[:, 1:] / summed[:, :1]).reshape(-1, 2, 2, 2)
    graph, attention = fits.mean(-1).transpose(2, 0, 1)
    delta = graph - attention
    ratio = graph / attention - 1
    return fits, dict(graph_mm=graph, attention_mm=attention, delta_mm=delta, relative=ratio)


def main(write):
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert FITS[:4] == (("111", 17), ("111", 42), ("attention", 17), ("attention", 42))
    ts, xy, values = load_inputs()
    block, weights = blocks(ts)
    assert weights.shape == (4097, 48)
    stats, details, counts, sums = [], [], [], []
    for h in (0, 6):
        totals, coverage = accumulate(ts, xy, values[:, :, h // 6, :5], h, block)
        counts.append(coverage)
        sums.extend((h, index, *row) for index, row in enumerate(totals))
        fits, metrics = evaluate(totals, weights)
        for k, label in enumerate(("near", "far")):
            for (model, seed), rmse in zip(FITS[:4], fits[0, k].ravel(), strict=True):
                details.append((h, label, model, seed, rmse))
        for name, x in metrics.items():
            group = {"near": x[:, 0], "far": x[:, 1]}
            if name in ("delta_mm", "relative"):
                group["near_minus_far"] = x[:, 0] - x[:, 1]
            for label, y in group.items():
                stats.append((h, label, name, y[0], *np.quantile(y[1:], [0.025, 0.975])))
    columns = ["lead", "block", "cases"] + [
        f"{d}_{model}_{seed}" for d in ("near", "far") for model, seed in FITS[:4]
    ]
    if write:
        pd.DataFrame(sums, columns=columns).to_csv(
            HERE / "block_sums.csv", index=False, float_format="%.16g", lineterminator="\n"
        )
    for title, df in [
        (
            "scores",
            pd.DataFrame(stats, columns=["lead", "distance", "metric", "estimate", "lo", "hi"]),
        ),
        (
            "fits",
            pd.DataFrame(details, columns=["lead", "distance", "model", "seed", "rmse_mm"]),
        ),
        ("support", pd.DataFrame(counts)),
    ]:
        print(df.to_string(index=False))
        if write:
            df.to_csv(
                HERE / f"{title}.csv", index=False, float_format="%.13g", lineterminator="\n"
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args().write)
