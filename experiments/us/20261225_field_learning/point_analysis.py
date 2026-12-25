"""Site-wise mean comparisons, eligible populations and intervention scores.

All functions accept an explicit array of observations. The separate release
driver is the only program that unpacks the new station archives.
"""

from time import monotonic
import numpy as np
import pandas as pd

from catalog import ALL, COHORTS, RESTRICTED, SEEDS, FACTORIAL, means, areas, contrasts
from domain import table, dump, STORE, read, digest, utc
from resampling import (
    Blocks,
    Macro,
    PRIMARY,
    DRAWS,
    stats,
    differences,
    ENDPOINTS,
    endpoints,
    ratio,
)


def eligible_mask(y, minimum=120):
    return np.isfinite(y).sum(0) >= minimum


def periods(ts):
    earlier = ts < utc("2026-01-01")
    return earlier, ~earlier


def station_mse(error):
    count = np.isfinite(error).sum(0)
    ss = np.nansum(np.square(error, dtype=np.float64), axis=0)
    return count, ratio(ss, count)


def annual_sensitivity(error, ts):
    count, mse = station_mse(error)
    years = [station_mse(error[ix]) for ix in periods(ts)]

    def macro(n, m, cut):
        valid = n >= cut
        return np.nanmean(np.where(valid, np.sqrt(m), np.nan), axis=0)

    results = dict(default=macro(count, mse, 120), tight=macro(count, mse, 360))
    for i, (n, m) in enumerate(years):
        results[str(2025 + i)] = macro(n, m, 120)
    results["annual"] = 0.5 * (results["2025"] + results["2026"])
    results["balanced"] = macro(
        np.minimum(years[0][0], years[1][0]), 0.5 * (years[0][1] + years[1][1]), 120
    )
    return {k: endpoints(v) for k, v in results.items()}


def record_coverage(y, ts, lat):
    rows = []
    counts = []
    for year, idx in zip(
        ("pooled", "2025", "2026"), (np.ones(len(y), bool), *periods(ts))
    ):
        obs = np.isfinite(y[idx])
        n = obs.sum(0)
        counts.append(n)
        for name, group in zip(COHORTS, areas(lat)):
            for k in range(7):
                v = n[group, k]
                rows.append(
                    dict(
                        period=year,
                        side=name,
                        lead=k,
                        proposed_stations=int(group.sum()),
                        issues=int(idx.sum()),
                        ever=int((v > 0).sum()),
                        records=int(v.sum()),
                        eligible120=int((v >= 120).sum()),
                        eligible360=int((v >= 360).sum()),
                        included_using_pooled120=int(
                            v[counts[0][group, k] >= 120].sum()
                        ),
                        eligible_records120=int(v[v >= 120].sum()),
                        eligible_records360=int(v[v >= 360].sum()),
                        fraction=v.sum() / (group.sum() * idx.sum()),
                    )
                )
    common = np.minimum(counts[1], counts[2]) >= 120
    return pd.DataFrame(rows), common.sum(0)


def errorsummary(y, p, required):
    out = []
    for k in range(7):
        err = p[:, required[:, k], k].astype(float) - y[:, required[:, k], k]
        err = err[np.isfinite(err)]
        q90, q95 = np.quantile(np.abs(err), [0.90, 0.95])
        out.append(
            dict(
                lead=k,
                records=len(err),
                sites=int(required[:, k].sum()),
                rmse=np.mean(err * err) ** 0.5,
                mae=np.mean(np.abs(err)),
                bias=err.mean(),
                p90=q90,
                p95=q95,
            )
        )
    return out


def change_table(results, side, include_primary=False):
    rows = []
    for im, mode in enumerate(("two_way", "time")):
        for i, name in enumerate(side):
            current = {
                k: v[:, im, i] for k, v in results.items() if i == 0 or k in RESTRICTED
            }
            values = differences(current, contrasts())
            if not values:
                continue
            for h in (0, 1, 6, 7):
                f = {k: v[:, h] for k, v in values.items()}
                primary = (
                    PRIMARY if i == 0 and include_primary and h in (0, 7) else None
                )
                stat = stats(f, primary)
                rows.append(
                    stat.assign(sampling=mode, region=name, endpoint=ENDPOINTS[h])
                )
            if i > 0:
                continue
            # Difference of the spatial transfer costs isolates a change
            # in the same-side vs opposite-side gap between parameterizations.
            if "opposite_relative" in current:
                values2 = {
                    "relative_interaction": (
                        current["opposite_relative"] - current["same_relative"]
                    )
                    - (current["opposite_absolute"] - current["same_absolute"])
                }
                for h in (0, 6, 7):
                    stat = stats({k: v[:, h] for k, v in values2.items()})
                    rows.append(
                        stat.assign(sampling=mode, region="all", endpoint=ENDPOINTS[h])
                    )
    return pd.concat(rows, ignore_index=True)


def macro_tables(
    sample,
    y,
    lat,
    tagset=ALL,
    reader=means,
    days=14,
    km=200,
    draws=DRAWS,
    secondary=False,
):
    ts = sample["ts"]
    geo = sample["q"]
    anchors = areas(lat)
    blocks = Blocks(ts, geo, days=days, km=km, draws=draws)
    obj = Macro(blocks, np.isfinite(y), minimum=120)
    results = {}
    byseed = []
    general = []
    robust = []
    summaries = []
    tic = monotonic()
    for name in tagset:
        scores = []
        pred = []
        variants = []
        groups = anchors if name in RESTRICTED and not secondary else anchors[:1]
        for seed, p in reader(name, lat):
            assert y.shape == p.shape and np.isfinite(p).all()
            error = p.astype(np.float64) - y
            vals = obj.evaluate(error, groups)
            assert np.isfinite(vals[0]).all()
            scores.append(vals)
            if secondary:
                continue
            for pos, region in enumerate(COHORTS[: len(groups)]):
                byseed.append(
                    dict(
                        model=name,
                        seed=seed,
                        region=region,
                        **dict(zip(ENDPOINTS, vals[0, 0, pos])),
                    )
                )
            checks = annual_sensitivity(error, ts)
            np.testing.assert_allclose(
                checks["default"], vals[0, 0, 0], rtol=0, atol=1e-10
            )
            variants.append(checks)
            pred.append(p)
            for row in errorsummary(y, p, obj.eligible):
                summaries.append(dict(model=name, seed=seed, **row))
        estimate = np.mean(scores, axis=0)
        results[name] = estimate
        if not secondary:
            for pos, region in enumerate(COHORTS[: len(groups)]):
                score = estimate[0, 0, pos]
                general.append(
                    dict(model=name, region=region, **dict(zip(ENDPOINTS, score)))
                )
            tests = {k: np.mean([v[k] for v in variants], axis=0) for k in variants[0]}
            if len(pred) == 2:
                avg = annual_sensitivity(
                    (pred[0].astype(float) + pred[1]) * 0.5 - y, ts
                )
                tests["ensemble"] = avg["default"]
            for name2, value in tests.items():
                robust.append(
                    dict(model=name, rule=name2, **dict(zip(ENDPOINTS, value)))
                )
        print(
            "point",
            name,
            np.round(estimate[0, 0, 0, [0, 6, 7]], 4),
            round(monotonic() - tic, 2),
            flush=True,
        )
    full_primary = set(FACTORIAL + ("attention", "wave", "kriging")) <= set(tagset)
    comparisons = change_table(
        results, COHORTS if not secondary else COHORTS[:1], full_primary
    )
    if secondary:
        return comparisons[comparisons.name.isin(PRIMARY)].assign(days=days, km=km)
    byseed = pd.DataFrame(byseed)
    raw = {}
    for seed in SEEDS:
        df = byseed[(byseed.region == "all") & byseed.seed.isin([seed, 0])]
        chg = differences(
            {
                r.model: np.array([getattr(r, k) for k in ENDPOINTS])
                for r in df.itertuples()
            },
            contrasts(),
        )
        for k, row in chg.items():
            raw[seed, k] = dict(seed=seed, name=k, **dict(zip(ENDPOINTS, row)))
    return dict(
        means=pd.DataFrame(general),
        mean_ci=comparisons,
        mean_seed=byseed,
        difference_seed=pd.DataFrame(raw.values()),
        mean_robustness=pd.DataFrame(robust),
        record_metrics=pd.DataFrame(summaries),
    ), blocks.records()


def removal_scores(sample, y, draws=DRAWS):
    folder = STORE / "removal"
    with np.load(folder / "plan.npz") as pack:
        ix = pack["ix"]
        tags = read(folder / "plan.json")["roles"]
        src = {
            key: [np.broadcast_to(pack[key][..., None], (*pack[key].shape, 7))]
            for key in ("idw", "kriging")
        }
        near = pack["near_km"]
        removed = pack["removed_sum"]
    src["continued"] = []
    for seed in SEEDS:
        path = STORE / f"removal_fp32/continued_{seed}.npz"
        assert digest(path) == read(path.with_suffix(".json"))["data"]
        with np.load(path) as f:
            src["continued"].append(f["p"])
    block = Blocks(
        sample["ts"][ix], sample["q"], draws=draws, anchor=sample["ts"].min()
    )
    target = y[ix]
    obj = Macro(block, np.isfinite(target), 20, eligible_mask(y))
    rows = []
    ci = []
    for method, series in src.items():
        paired = {}
        for j, k in enumerate(tags):
            scores = [
                obj.evaluate(v[j].astype(float) - target)[:, :, 0] for v in series
            ]
            paired[k] = np.mean(scores, axis=0)
            change = np.mean(
                [np.abs(v[j].astype(float) - v[0]).mean((0, 1)) for v in series], axis=0
            )
            for h in (0, 1, 6, 7):
                rows.append(
                    dict(
                        model=method,
                        case=k,
                        endpoint=ENDPOINTS[h],
                        macro=paired[k][0, 0, h],
                        mean_abs_prediction_change=endpoints(change)[h],
                        median_nearest_km=np.median(near[j]),
                        mean_removed_obs=removed[j].mean(),
                        eligible_sites=obj.eligible[:, h].sum()
                        if h != 7
                        else obj.eligible[:, 1:].sum(0).min(),
                    )
                )
        effects = differences(
            paired,
            [(k, tags[0]) for k in tags[1:]] + [(tags[1], k) for k in tags[2:]],
            False,
        )
        for im, mode in enumerate(("two_way", "time")):
            for h in (0, 1, 6, 7):
                ci.append(
                    stats({k: v[:, im, h] for k, v in effects.items()}).assign(
                        model=method, endpoint=ENDPOINTS[h], sampling=mode
                    )
                )
    return pd.DataFrame(rows), pd.concat(ci, ignore_index=True)


def run(sample, y, lat, folder):
    folder.mkdir(exist_ok=True, parents=True)
    coverage, common = record_coverage(y, sample["ts"], lat)
    table(folder / "coverage.csv", coverage)
    tables, block_info = macro_tables(sample, y, lat)
    options = []
    keys = FACTORIAL + ("kriging", "wave", "attention")
    for days, km in ((7, 100), (28, 300)):
        options.append(
            macro_tables(sample, y, lat, keys, days=days, km=km, secondary=True)
        )
    tables["block_sensitivity"] = pd.concat(options, ignore_index=True)
    tables["removal"], tables["removal_ci"] = removal_scores(sample, y)
    for name, frame in tables.items():
        table(folder / (name + ".csv"), frame)
    dump(folder / "resampling.json", dict(main=block_info, balanced_n=common.tolist()))
