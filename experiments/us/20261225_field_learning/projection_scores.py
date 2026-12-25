"""Western field-energy accounting on development layouts and fixed predictions."""

from time import monotonic
import numpy as np
import pandas as pd

from catalog import contrasts, means, PRED, SEEDS
from domain import HERE, dump, table
from point_analysis import eligible_mask
from resampling import Blocks, differences, DRAWS, FACTORIAL, stats
from spatial_projection import (
    LEADS,
    NAMES,
    TOL,
    operators,
    energy,
    check_sum,
    select_pairs,
    trace_scores,
)

DEV = FACTORIAL + ("full_raw", "attention", "trees")
PANEL = DEV + ("continued", "motion_zero", "column_fixed", "column_adaptive", "kriging")
LAWS = (
    "independent",
    "neural",
    "stationary",
    "local_ml",
    "support_ml",
    "broad_ml",
    "field_ml",
)
TERMS = ("observed", "prediction", "loss", "twice_cross")


def support(y, minimum=120):
    ok = (np.isfinite(y) & eligible_mask(y, minimum)[None]).all(2)
    t = np.flatnonzero(ok.sum(1) >= 12)
    if not len(t):
        raise ValueError("No complete fields with at least 12 stations")
    return t, ok[t]


def evaluate(ts, q, y, members, covariance=None, minimum=120):
    """Score matched station sets, member before ensemble or layout averaging."""
    tic = monotonic()
    assert y.shape == (len(ts), len(q), 7)
    assert len(members) and all(m.shape == (*y.shape[:2], 2) for m in members.values())
    ix, available = support(y, minimum)
    rows = list(members)
    pred = np.stack(list(members.values()), axis=1)
    target = y[..., list(LEADS)]
    n = len(ix)
    result = np.empty((n, len(rows), len(LEADS), len(TERMS), len(NAMES)))
    uncertainty = None
    if covariance is not None:
        scales, archive, positions = covariance
        uncertainty = np.empty((n, len(SEEDS), len(LAWS), len(LEADS), len(NAMES)))
    ranks = []
    dofs = []
    for k, b in enumerate(ix):
        stations = np.flatnonzero(available[k])
        a, rank = operators(q[stations])
        ranks.append(rank[-1])
        dofs.append(np.trace(a, axis1=-2, axis2=-1))
        result[k] = energy(a, target[b, stations], pred[b][:, stations])
        if covariance is not None:
            u, v, idx = select_pairs(stations, len(q))
            for j in range(len(SEEDS)):
                rho = archive[j][b][:, positions, :][:, :, idx]
                scale = scales[j][b, stations]
                uncertainty[k, j] = trace_scores(a, scale, rho, u, v)
        if (k + 1) % 400 == 0:
            print("projection", k + 1, round(monotonic() - tic, 1), flush=True)
    check_sum(result)
    check_sum(np.asarray(dofs))
    if covariance is not None:
        check_sum(uncertainty)
    counts = available.sum(1)
    info = dict(
        input_issues=len(ts),
        retained=n,
        eligible_stations=int(eligible_mask(y, minimum).all(-1).sum()),
        minimum=int(minimum),
        minimum_n=int(counts.min()),
        maximum_n=int(counts.max()),
        mean_n=float(counts.mean()),
        site_issues=int(counts.sum()),
        full_rank_min=int(min(ranks)),
        full_rank_max=int(max(ranks)),
        average_trace=dict(zip(NAMES, np.mean(dofs, axis=0).tolist())),
        relative_singular_cutoff=TOL,
        max_closure_error=float(
            np.max(np.abs(result[..., 0, :] - result[..., 1:, :].sum(-2)))
        ),
        max_total_error=float(
            np.max(np.abs(result[..., -1] - result[..., :5].sum(-1)))
        ),
    )
    return ix, rows, result, uncertainty, info


def trajectory(blocks, arr):
    """Issue weights equal one, preserving the complete multi-station vector."""
    n = len(arr)
    z = blocks.series(arr.reshape(n, -1), np.ones((n, 1)))
    return z.reshape(-1, *arr.shape[1:])


def intervals(result, **labels):
    data = []
    for j, h in enumerate(LEADS):
        for k, direction in enumerate(NAMES):
            estimates = stats({key: val[:, j, k] for key, val in result.items()})
            data.append(estimates.assign(lead=h, direction=direction, **labels))
    return pd.concat(data, ignore_index=True)


def compact(ts, q, values, draws=DRAWS):
    ix, rows, result, uncertainty, info = values
    blocks = Blocks(ts[ix], q, draws=draws, anchor=ts.min())
    info["resampling"] = dict(
        days=blocks.days,
        draws=blocks.draws,
        seed=blocks.seed,
        time_blocks=len(blocks.time),
        issues_per_time_block=np.bincount(blocks.t).tolist(),
        sampling="Time only. Fields and fits stay paired.",
    )
    scores = {}
    data = []
    raw = result.mean(0)
    for (model, seed, layout), obs in zip(rows, raw):
        for h, score in zip(LEADS, obs):
            for k, direction in enumerate(NAMES):
                data.append(
                    dict(
                        model=model,
                        seed=seed,
                        layout=layout,
                        lead=h,
                        direction=direction,
                        **dict(zip(TERMS, score[:, k])),
                    )
                )
    df = pd.DataFrame(data)
    groups = (
        df.groupby(["model", "lead", "direction"], sort=False)[list(TERMS)]
        .mean()
        .reset_index()
    )
    for tag in dict.fromkeys(r[0] for r in rows):
        ids = [i for i, row in enumerate(rows) if row[0] == tag]
        scores[tag] = trajectory(blocks, result[:, ids][:, :, :, 2, :].mean(1))
        np.testing.assert_allclose(
            scores[tag][0],
            groups[groups.model == tag].loss.to_numpy().reshape(2, -1),
            rtol=1e-10,
            atol=1e-10,
        )
    pairs = differences(scores, contrasts())
    if pairs:
        check_sum(np.stack(list(pairs.values())))
    frames = dict(members=df, energy=groups, loss=intervals(scores))
    if pairs:
        frames["effects"] = intervals(pairs)
    if uncertainty is not None:
        # Same forecast, sites and marginal variances across spatial laws.
        idx = [rows.index(("continued", seed, "new")) for seed in SEEDS]
        observed, prediction, loss, cross = np.moveaxis(result[:, idx], 3, 0)
        np.testing.assert_allclose(
            observed - prediction - loss, cross, rtol=1e-10, atol=1e-8
        )
        mean = uncertainty.mean(1)
        std = {}
        for i, law in enumerate(LAWS):
            std[law] = trajectory(blocks, mean[:, i])
        mean_cross = trajectory(blocks, cross.mean(1))
        forecast = {name: val - scores["continued"] for name, val in std.items()}
        np.testing.assert_allclose(
            np.ptp(np.stack([v[..., -1] for v in forecast.values()]), axis=0),
            0,
            atol=1e-8,
        )
        frames["covariance"] = pd.concat(
            [
                intervals(std, metric="predicted_error_energy"),
                intervals(forecast, metric="predicted_minus_realized_error_energy"),
                intervals(
                    {k: v - mean_cross for k, v in forecast.items()},
                    metric="predicted_minus_observed_field_energy",
                ),
            ],
            ignore_index=True,
        )
        info["max_total_variance_difference"] = float(
            np.ptp(uncertainty[..., -1], axis=2).max()
        )
    return frames, info


def export(folder, prefix, bundle):
    frames, info = bundle
    for name, frame in frames.items():
        table(folder / f"{prefix}_{name}.csv", frame)
    dump(folder / f"{prefix}_checks.json", info)


def development():
    from dev_statistics import dev_data, get

    ts, q, y, labels = dev_data()
    members, hashes = {}, {}
    for tag in DEV:
        for seed in SEEDS:
            err, sha = get(tag, seed, ts, labels)
            hashes[f"{tag}_{seed}"] = sha
            for k, layout in enumerate(labels):
                if float(layout.split("_")[-1]) != 0.2:
                    continue
                # The development archive holds p * 45 + 80 - y in mm.
                np.testing.assert_array_equal(np.isfinite(err[k]), np.isfinite(y))
                members[tag, seed, layout] = (
                    y[..., list(LEADS)].astype(float) + err[k][..., list(LEADS)]
                )
    assert len(members) == len(DEV) * 6
    bundle = compact(ts, q, evaluate(ts, q, y, members))
    bundle[1]["input_hashes"] = hashes
    export(HERE, "development_projection", bundle)


def archive_data():
    from forecast_pairs import METHODS, cached
    from assess_law import BASE

    scales, archive = [], []
    for seed in SEEDS:
        archive.append(cached(seed))
        with np.load(PRED / f"continued_{seed}.npz") as data:
            scales.append((data["s"] * np.array(BASE["scale"]))[..., list(LEADS)])
    return scales, archive, [METHODS.index(k) for k in LAWS[1:]]


def run(sample, y, lat, folder, tags=PANEL):
    members = {}
    for tag in tags:
        for seed, p in means(tag, lat):
            members[tag, seed, "new"] = p[..., list(LEADS)]
    ts, q = sample["ts"], sample["q"]
    values = evaluate(ts, q, y, members, archive_data())
    bundle = compact(ts, q, values)
    export(folder, "projection", bundle)


if __name__ == "__main__":
    development()
