"""Spatial differences of the frozen factorial fields. See plan.json for estimands."""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
SPATIAL = HERE.parent / "20261228_spatial_increments"
sys.path[:0] = [str(SPATIAL), str(HERE.parent / "20261228_western_alignment")]

EDGES = (0, 25, 50, 100, 150, 300, 600, 1000, 5000)
NAMES = (
    "gain_without",
    "gain_with",
    "interaction",
    "alignment",
    "joint",
    "energy_g",
    "energy_q",
    "cross",
    "cos_cross",
    "endpoint_sum",
    "twice_cov",
    "delta_mse",
    "delta_rmse",
)


# One row per pair and issue, four fits per cell (H, seed).
def terms(x):
    a, b, c, d = x[:, :16].reshape(-1, 4, 2, 2).transpose(1, 0, 2, 3)
    g, q = b - a, c - a

    def avg(u):
        return u.mean((1, 2))

    return np.column_stack(
        [
            np.ones(len(x)),
            avg(a * a - b * b),
            avg(c * c - d * d),
            avg(2 * g * q),
            avg(d * d - (a + g + q) ** 2),
            avg(g * g),
            avg(q * q),
            avg(g * q[:, :, ::-1]),
            d[:, 1] ** 2,
            x[:, 16:] ** 2,
        ]
    )


def metrics(s):
    v = s[:, 1:] / s[:, :1]
    f, z, a, j, eg, eq, c = v[:, :7].T
    np.testing.assert_allclose(f - z, a + j, rtol=1e-10, atol=1e-10)
    rho = c / np.sqrt(eg * eq)
    assert np.max(np.abs(rho)) < 1 + 1e-9
    diff = (np.sqrt(v[:, 7:9]) - np.sqrt(v[:, 9:11])).mean(1)
    endpoint, cov = v[:, 11:].T
    dm = (v[:, 7:9] - v[:, 9:11]).mean(1)
    np.testing.assert_allclose(dm, endpoint - cov, rtol=1e-10, atol=1e-10)
    return np.column_stack((f, z, f - z, a, j, eg, eq, c, rho, endpoint, cov, dm, diff))


def centred(x, ids, counts):
    means = np.stack([np.bincount(ids, v, minlength=len(counts)) for v in x.T], 1)
    return x - (means / counts.clip(min=1)[:, None])[ids]


def totals(ts, h, x, u, v, block, near):
    month = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
    sums = np.zeros((block.max() + 1, 14))
    edges = np.zeros((len(u), 14))
    for m in np.unique(month):
        t = np.flatnonzero(month == m)
        ok = np.isfinite(x[t, :, 0])
        k, i = np.nonzero(ok[:, u] & ok[:, v])
        n = np.bincount(i, minlength=len(u))
        keep = n[i] >= 6
        if not keep.any():
            continue
        k, i = t[k[keep]], i[keep]
        values = x[k, u[i]] - x[k, v[i]]
        y = centred(values, i, n)
        first = centred(x[k, u[i], 14:], i, n)
        second = centred(x[k, v[i], 14:], i, n)
        np.testing.assert_allclose(first - second, y[:, 14:], atol=1e-10)

        def contrast(p):
            return ((p[:, 0] - p[:, 2]) + (p[:, 1] - p[:, 3])) / 2

        scores = np.column_stack(
            [terms(y), contrast(first**2 + second**2), contrast(2 * first * second)]
        )
        labels = block[k]
        starts = np.r_[0, np.nonzero(np.diff(labels))[0] + 1]
        sums[labels[starts]] += np.add.reduceat(scores, starts, axis=0)
        if near:
            np.add.at(edges, i, scores)
    return sums, edges


def sensitivity(edges, u, v):
    assert np.all(edges[:, 0] >= 0)
    sites = np.unique(np.r_[u[edges[:, 0] > 0], v[edges[:, 0] > 0]])
    out = np.stack([edges[(u != s) & (v != s)].sum(0) for s in sites])
    return metrics(out)[:, -1]


def compute():
    import analyze
    import alignment

    ts, xy, data = analyze.load_inputs()
    cache = Path(os.environ["ZWD_FIELD_CACHE"])
    time, truth, entries = alignment.released(cache)
    np.testing.assert_array_equal(time, ts)
    err, _ = alignment.load_errors(cache, entries, truth)
    att = data[..., 3:5] - data[..., 0:1]
    x = np.concatenate(
        [err.reshape(16, len(ts), len(xy), 2).transpose(1, 2, 3, 0), att], 3
    )
    x[~np.isfinite(data[..., 0])] = np.nan
    np.testing.assert_allclose(
        x[..., 14:16], data[..., 1:3] - data[..., 0:1], equal_nan=True
    )
    blocks, w = analyze.blocks(ts)
    i, j = np.triu_indices(len(xy), 1)
    dist = pdist(xy) * 1000
    ref = pd.read_csv(SPATIAL / "intervals.csv")
    ref = ref.query(
        "panel=='pair_month' and comparison=='111-attention' and metric=='rmse_mm'"
    ).set_index(["band", "lead"])
    counts = (
        pd.read_csv(SPATIAL / "scores.csv")
        .query("panel=='pair_month' and model=='111'")
        .set_index(["band", "lead"])
    )
    results, draws, checks, blocks_out = [], [], [], []
    for h in (0, 6):
        for low, r in zip(EDGES, EDGES[1:]):
            group = f"km{low}_{r}"
            mask = (dist > low) & (dist <= r)
            u, v = i[mask], j[mask]
            sums, edges = totals(ts, h, x[:, :, h // 6], u, v, blocks, low == 0)
            n = int(sums[:, 0].sum())
            terms_frame = pd.DataFrame(
                sums,
                columns=[
                    "n",
                    "off",
                    "on",
                    "align",
                    "joint",
                    "g2",
                    "q2",
                    "cross",
                    "g17",
                    "g42",
                    "a17",
                    "a42",
                    "P",
                    "C",
                ],
            )
            terms_frame.insert(0, "block", np.arange(len(sums)))
            terms_frame.insert(0, "band", group)
            terms_frame.insert(0, "lead", h)
            blocks_out.append(terms_frame)
            assert n == counts.loc[(group, h), "records"]
            sample = metrics(w @ sums)
            draws.append(sample[:, -1])
            lo, hi = np.percentile(sample[1:], [2.5, 97.5], axis=0)
            np.testing.assert_allclose(
                [sample[0, -1], lo[-1], hi[-1]],
                ref.loc[(group, str(h)), ["estimate", "lo", "hi"]].to_numpy(float),
                atol=1e-9,
            )
            for k, name in enumerate(NAMES):
                results.append(
                    dict(
                        lead=h,
                        band=group,
                        records=n,
                        metric=name,
                        estimate=sample[0, k],
                        lo=lo[k],
                        hi=hi[k],
                    )
                )
            if low == 0:
                np.testing.assert_allclose(edges.sum(0), sums.sum(0), rtol=1e-10)
                omitted = sensitivity(edges, u, v)
                checks.append(
                    dict(
                        lead=h,
                        site_count=len(omitted),
                        min_mm=float(omitted.min()),
                        max_mm=float(omitted.max()),
                        sign_changes=int((omitted * sample[0, -1] <= 0).sum()),
                    )
                )
            print(group, h, n, sample[0, [0, 1, 2, 8, -1]].round(4), flush=True)
    d = np.stack(draws, 1)
    se = d[1:].std(0, ddof=1)
    crit = np.quantile(np.max(np.abs(d[1:] - d[0]) / se, axis=1), 0.95)
    allrows = pd.DataFrame(results)
    sel = allrows.metric == "delta_rmse"
    allrows.loc[sel, "sim_lo"] = d[0] - crit * se
    allrows.loc[sel, "sim_hi"] = d[0] + crit * se
    print(checks, crit)
    return (
        pd.concat(blocks_out, ignore_index=True),
        allrows,
        dict(leave_one_site_out=checks, max_t_critical=float(crit), family=len(se)),
    )


if __name__ == "__main__":
    blocks, scores, checks = compute()
    if "--write" in sys.argv:
        blocks.to_csv(
            HERE / "blocks.csv", index=False, float_format="%.16g", lineterminator="\n"
        )
        scores.to_csv(
            HERE / "scales.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
        (HERE / "checks.json").write_bytes(
            (json.dumps(checks, indent=2) + "\n").encode()
        )
    else:
        pd.testing.assert_frame_equal(
            blocks,
            pd.read_csv(HERE / "blocks.csv"),
            check_exact=False,
            rtol=1e-9,
            atol=1e-9,
            check_dtype=False,
        )
        pd.testing.assert_frame_equal(
            scores,
            pd.read_csv(HERE / "scales.csv"),
            check_exact=False,
            rtol=1e-8,
            atol=1e-9,
        )
        previous = json.loads((HERE / "checks.json").read_bytes())
        np.testing.assert_allclose(previous["max_t_critical"], checks["max_t_critical"])
        for a, b in zip(
            previous["leave_one_site_out"], checks["leave_one_site_out"], strict=True
        ):
            for k in a:
                np.testing.assert_allclose(a[k], b[k])
