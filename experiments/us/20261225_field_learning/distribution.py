"""Distributional checks at the site, threshold and whole-field levels."""

import numpy as np
import pandas as pd

from assess_law import BASE, combined
from catalog import PRED, SEEDS
from domain import table, STORE
from point_analysis import eligible_mask
from tails import parameters, cdf, quantile, crps_student, nll
from resampling import Blocks, stats, ratio, time_sum, DRAWS
from law_intervals import pooled
from strata import dynamic, band
from geostatistics import FILE

LEVELS = (50, 100, 150, 200)
BINS = (0.0, 0.01, 0.05, 0.10, 0.20, 0.4, 0.6, 0.8, 0.90, 0.95, 0.99, 1.0)
CDFS = (
    0,
    5,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    110,
    120,
    130,
    140,
    150,
    160,
    180,
    200,
    225,
    250,
    275,
    300,
    350,
    400,
)


def summarize(draws, keys):
    vals = dict(zip(keys, draws.T))
    for key in keys[1:]:
        vals[key + "-gaussian"] = vals[key] - vals["gaussian"]
    vals["student_site-student_field"] = vals["student_site"] - vals["student_field"]
    return stats(vals)


def field_distributions(field, blocks, params):
    focus = field[field.model == "field_ml"]
    rows = []
    for name, frame in focus.groupby("group"):
        frame = frame.sort_values(["idx", "seed"])
        assert frame.groupby("idx").size().eq(len(SEEDS)).all()
        size = frame.sites.to_numpy() * 7
        quad = frame.quadratic.to_numpy(float)
        term = frame.log_scale.to_numpy(float)
        vals = np.stack([nll(quad, size, v) + term for v in params.values()], 1)
        np.testing.assert_allclose(vals[:, 0], frame.nll, rtol=1.0e-10, atol=1.0e-10)
        idx = frame.idx.unique()
        y = np.zeros((len(blocks.t), len(params)))
        y[idx] = vals.reshape(len(idx), len(SEEDS), len(params)).mean(1)
        count = np.zeros((len(blocks.t), 1))
        count[idx] = 1
        sims = blocks.series(y, count)
        rows.append(summarize(sims, tuple(params)).assign(group=name, issues=len(idx)))
    return pd.concat(rows, ignore_index=True)


def within(yy, mu, sd, nu):
    err = mu - yy
    u = err / sd
    scores = dict(
        nll=nll(u * u, 1, nu) + np.log(sd),
        crps=crps_student(err, sd, nu),
        negative=cdf(-mu / sd, nu),
    )
    for prob in (50, 90, 95, 99):
        radius = quantile((1 + prob / 100) / 2, nu)
        scores["cover" + str(prob)] = (np.abs(u) <= radius).astype(float)
        scores["width" + str(prob)] = 2 * radius * sd
    for level in LEVELS:
        scores["brier" + str(level)] = (cdf((mu - level) / sd, nu) - (yy > level)) ** 2
    return scores


def reliability(y, mu, sd, nu):
    for level in LEVELS:
        prob = cdf((mu - level) / sd, nu)
        bucket = np.searchsorted(BINS[1:-1], prob, side="right")
        flag = (y > level).astype(float)
        n = np.bincount(bucket, minlength=len(BINS) - 1)
        for i, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
            ix = bucket == i
            yield dict(
                threshold=level,
                lower=lo,
                upper=hi,
                records=int(n[i]),
                sum_probability=prob[ix].sum(),
                events=int(flag[ix].sum()),
                squared_loss=((prob[ix] - flag[ix]) ** 2).sum(),
            )


def aggregate_prob(rows):
    df = pd.DataFrame(rows)
    group = ["model", "lead", "threshold", "lower", "upper"]
    agg = df.groupby(group, sort=False, as_index=False)[
        ["records", "sum_probability", "events", "squared_loss"]
    ].sum()
    # The seed-specific probabilities may occupy different reliability bins.
    for name, column in [
        ("forecast", "sum_probability"),
        ("observed", "events"),
        ("brier", "squared_loss"),
    ]:
        agg[name] = agg[column].div(agg.records.where(agg.records > 0))
    return agg.rename(columns={"records": "seed_records"})


def assess(y, files, blocks, params, strata):
    scores = []
    events = []
    cdfs = []
    bands = []
    for lead in range(7):
        ok = np.isfinite(y[:, :, lead])
        truth = y[:, :, lead]
        count = time_sum(ok, blocks.t)
        fitted = []
        for seed, (p, s) in files.items():
            mu, sd = p[:, :, lead], s[:, :, lead]
            levels = []
            for tag, nu in params.items():
                metrics = within(truth, mu, sd, nu)
                totals = np.stack(
                    [
                        time_sum(np.where(ok, x, 0.0), blocks.t)
                        for x in metrics.values()
                    ],
                    -1,
                )
                levels.append(totals)
                if lead not in (0, 6):
                    continue
                a, b, c = truth[ok], mu[ok], sd[ok]
                events.extend(
                    dict(seed=seed, lead=lead, model=tag, **v)
                    for v in reliability(a, b, c, nu)
                )
                for value in CDFS:
                    cdfs.append(
                        dict(
                            model=tag,
                            seed=seed,
                            lead=lead,
                            mm=value,
                            n=len(a),
                            observed=(a <= value).mean(),
                            point=(b <= value).mean(),
                            predictive=cdf((value - b) / c, nu).mean(),
                        )
                    )
                xvars = {
                    **strata,
                    "prediction": (
                        band(mu, LEVELS),
                        ["<50", "50-100", "100-150", "150-200", ">=200"],
                    ),
                }
                for group, (idx, labels) in xvars.items():
                    for i, label in enumerate(labels):
                        which = ok & (idx == i)
                        if not which.any():
                            continue
                        pred = mu[which]
                        obs = truth[which]
                        bands.append(
                            dict(
                                seed=seed,
                                lead=lead,
                                model=tag,
                                group=group,
                                level=label,
                                n=len(pred),
                                mean_p=pred.mean(),
                                mean_y=obs.mean(),
                                rmse=np.mean((pred - obs) ** 2) ** 0.5,
                                **{
                                    name: metrics[name][which].mean()
                                    for name in (
                                        "cover90",
                                        "width90",
                                        "cover99",
                                        "crps",
                                        "nll",
                                        "negative",
                                    )
                                },
                            )
                        )
            fitted.append(np.stack(levels, -1))
        vals = np.mean(fitted, axis=0)
        style, keys = list(metrics), tuple(params)
        raw = np.concatenate((count[..., None], vals.reshape(*count.shape, -1)), -1)
        for sampling, space in (("two_way", blocks.station), ("time", None)):
            draws = pooled(raw, blocks.B, space)
            draws = ratio(draws[:, 1:], draws[:, :1]).reshape(
                len(draws), len(style), len(keys)
            )
            for j, key in enumerate(style):
                scores.append(
                    summarize(draws[:, j], keys).assign(
                        metric=key, lead=lead, sampling=sampling, n=int(count.sum())
                    )
                )
        print("tail diagnostics", lead, flush=True)
    curve = (
        pd.DataFrame(cdfs)
        .drop(columns="seed")
        .groupby(["model", "lead", "mm"], sort=False, as_index=False)
        .mean()
    )
    return dict(
        tails_marginal=pd.concat(scores, ignore_index=True),
        tail_reliability=aggregate_prob(events),
        tail_cdf=curve,
        tail_bands=pd.DataFrame(bands),
    )


def run(sample, y, lat, folder):
    target = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    blocks = Blocks(sample["ts"], sample["q"], draws=DRAWS)
    params = parameters()
    field, _ = combined(STORE / "verification/law", [f"west_{s}" for s in SEEDS])
    panel = field_distributions(field, blocks, params)
    data = {}
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as f:
            data[seed] = (f["p"].astype(float), f["s"] * np.asarray(BASE["scale"]))
    with np.load(FILE) as obs:
        strata = dynamic(sample, obs)
    subset = {k: strata[k] for k in ("season", "nearest_km", "variation_6h")}
    frames = assess(target, data, blocks, params, subset)
    frames["tails_field"] = panel
    for tag, frame in frames.items():
        table(folder / f"{tag}.csv", frame)
