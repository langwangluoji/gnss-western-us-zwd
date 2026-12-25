"""Disjoint matches at nearly equal predicted ground ZWD, after profile inspection."""

import argparse

import numpy as np
import pandas as pd

from domain import HERE, table
from resampling import multiplicities, stats, DRAWS, ratio
from vertical_score import observations, predicted, LEVELS, METHODS


def match(data, bottom, limit):
    stamp = pd.to_datetime(data.nominal)
    strata = pd.DataFrame(
        dict(
            site=data.station.to_numpy(),
            month=(stamp.dt.year * 100 + stamp.dt.month).values,
            cycle=stamp.dt.hour.values,
            tick=data.hour.to_numpy(),
            bottom=bottom,
        )
    )
    valid = strata.cycle.isin([0, 12])
    groups = (
        strata[valid]
        .sort_values(["bottom", "tick"])
        .groupby(["site", "month", "cycle"])
    )
    i, j = [], []
    for _, visits in groups:
        order = visits.index.to_numpy()
        k = 0
        while k + 1 < len(order):
            a, b = order[k : k + 2]
            if bottom[b] - bottom[a] <= limit:
                i.append(a)
                j.append(b)
                k += 2
            else:
                k += 1
    a, b = np.asarray(i, int), np.asarray(j, int)
    assert len(np.unique(np.r_[a, b])) == 2 * len(a) and len(a) > 0
    for key in ("site", "month", "cycle"):
        np.testing.assert_array_equal(strata[key].values[a], strata[key].values[b])
    assert np.max(abs(bottom[b] - bottom[a])) <= limit
    return a, b, strata.month.values[a], strata.site.values[a]


def floor_error(x, y):
    """Pointwise minimum absolute error over a shared fraction c in [0,1]."""
    return np.abs(y - np.clip(y, np.minimum(0, x), np.maximum(0, x)))


def pool(time, place, errors, draws=DRAWS):
    labels, t = np.unique(time, return_inverse=True)
    sites, k = np.unique(place, return_inverse=True)
    a = multiplicities(len(labels), draws, np.random.default_rng(20572))
    b = multiplicities(len(sites), draws, np.random.default_rng(20697))
    index = t.ravel() * len(sites) + k.ravel()

    def matrix(values):
        return np.bincount(
            index, weights=values, minlength=len(labels) * len(sites)
        ).reshape(len(labels), len(sites))

    n = matrix(None)
    denominator = ((a @ n) * b).sum(1)
    values = {}
    separate = pd.DataFrame(dict(station=sites, pairs=n.sum(0)))
    for name, err in errors.items():
        m = matrix(err**2)
        values[name] = np.sqrt(ratio(((a @ m) * b).sum(1), denominator))
        separate[name] = np.sqrt(m.sum(0) / n.sum(0))
    return values, separate


def evaluate(frame, forecasts, period, datum, offset, limit, draws=DRAWS):
    use = (
        frame[("localgap" if datum == "local" else "gap") + str(offset)].to_numpy()
        <= 500
    )
    data = frame[use].reset_index(drop=True)
    pred = {key: value[:, use].mean(0) for key, value in forecasts.items()}
    ground = pred["continued"][:, 0]
    a, b, months, sites = match(data, ground, limit)
    x = ground[b] - ground[a]
    assert np.min(x) >= 0
    layer = data[datum + str(offset)].to_numpy()
    y = layer[b] - layer[a]
    bound = floor_error(x, y)
    fixed = x * (1 - np.exp(-offset / 2200.0))
    assert np.all(bound <= np.abs(y - fixed) + 1.0e-10)
    errors = dict(zero=y, constant_fraction_bound=bound, exponential=y - fixed)
    extras = []
    for name, p in pred.items():
        predicted_drop = p[:, 0] - p[:, LEVELS.index(offset)]
        change = predicted_drop[b] - predicted_drop[a]
        errors[name] = y - change
        extras.append(
            dict(
                method=name,
                observed_rms=float(np.sqrt(np.mean(y**2))),
                predicted_rms=float(np.sqrt(np.mean(change**2))),
                sign_match=float((np.sign(y) == np.sign(change)).mean()),
                cosine=float(y @ change / (np.linalg.norm(y) * np.linalg.norm(change))),
            )
        )
    rmse, site = pool(months, sites, errors, draws)
    diffs = {
        "continued-" + ref: rmse["continued"] - rmse[ref]
        for ref in ("exponential", "zero", "constant_fraction_bound")
    }
    if "column_adaptive" in pred:
        diffs["column_adaptive-column_fixed"] = (
            rmse["column_adaptive"] - rmse["column_fixed"]
        )
    m = dict(
        period=period,
        source=datum,
        offset_m=offset,
        limit_mm=limit,
        pairs=len(a),
        sites=len(np.unique(sites)),
        time_blocks=len(np.unique(months)),
        surface_mae=x.mean(),
        time_gap_median_hours=np.median(abs(data.hour.values[b] - data.hour.values[a])),
    )
    score = (
        stats(rmse)
        .merge(pd.DataFrame(extras), left_on="name", right_on="method", how="left")
        .drop(columns=["method"])
    )
    return score.assign(**m), stats(diffs).assign(**m), site.assign(**m)


def run(check):
    results = []
    for period, when in [("2019", "nominal"), ("2022-25", "release")]:
        frame = observations(period, when)
        tags = ("continued", "kriging") if check else METHODS
        models, frame = predicted(frame, period, tags)
        for datum in ("igra", "local") if period == "2019" else ("igra",):
            for h in (500,) if check else LEVELS[1:]:
                for limit in [2] if check else [1, 2, 5]:
                    out = evaluate(frame, models, period, datum, h, limit)
                    results.append(out)
                    if h == 500 and limit == 2:
                        print(
                            period,
                            datum,
                            out[0][["name", "estimate", "pairs", "sites", "cosine"]]
                            .round(4)
                            .to_string(index=False),
                        )
                        print(
                            out[1][["name", "estimate", "lo", "hi"]]
                            .round(5)
                            .to_string(index=False)
                        )
    if not check:
        for k, key in enumerate(("scores", "changes", "stations")):
            table(
                HERE / f"matched_layers_{key}.csv",
                pd.concat([v[k] for v in results], ignore_index=True),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
