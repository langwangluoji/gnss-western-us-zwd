"""Frozen forecast law, calibration and allocation of uncertainty across scales."""

import numpy as np
import pandas as pd

from assess_law import METHODS, BASE, score, combined, summarize, fitted_ml
from catalog import PRED, SEEDS
from domain import STORE, table, read, digest
from law_intervals import PairedScores, field_intervals, marginal_intervals, crps
from point_analysis import eligible_mask
from resampling import Blocks, DRAWS


def files():
    pred = {s: PRED / f"continued_{s}.npz" for s in SEEDS}
    for path in pred.values():
        record = read(path.with_suffix(".json"))
        assert digest(path) == record["data"] and record["law"]
    return pred


def groups(sample):
    dt = pd.DatetimeIndex(sample["ts"].astype("datetime64[h]"))
    now = sample["z"][sample["ts"] - int(sample["start"])]
    counts = np.isfinite(now).sum(1)
    return dict(
        season=np.asarray(["DJF", "MAM", "JJA", "SON"])[(dt.month.values % 12) // 3],
        year=dt.year.values.astype(str),
        references=np.asarray(["<140", "140-143", ">=144"])[
            np.searchsorted([140, 144], counts, side="right")
        ],
    )


def score_by_group(field, sample):
    result = []
    sub = field[field.group == "network"].copy()
    cols = [
        "nll",
        "log_scale",
        "quadratic",
        "mean_cover0",
        "mean_cover6",
        "mean_var0",
        "mean_var6",
        "mean_se0",
        "mean_se6",
        "mean_crps0",
        "mean_crps6",
    ]
    for name, series in groups(sample).items():
        tmp = sub.assign(level=series[sub.idx])
        aggregated = tmp.groupby(["level", "model"])
        df = aggregated[cols].mean()
        df["issues"] = aggregated.idx.nunique()
        result.append(df.reset_index().assign(group=name))
    return pd.concat(result, ignore_index=True)


def evaluate(sample, y, latitude, forecasts, cache, draws=DRAWS):
    """The caller supplies y after release. Synthetic tests use fixture forecasts."""
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    observer = PairedScores(blocks, sample["q"].astype(float), forecasts.keys())
    score(
        sample,
        y,
        forecasts,
        "west",
        cache,
        latitude=latitude,
        extra=True,
        fitted=fitted_ml(time_controls=True),
        observer=observer,
    )
    field, duo = combined(cache, [f"west_{s}" for s in forecasts])
    for h in (0, 6):
        field[f"mean_crps{h}"] = crps(
            np.sqrt(field[f"mean_se{h}"]), np.sqrt(field[f"mean_var{h}"])
        )
        field[f"mean_width{h}"] = (
            2 * 1.6448536269514722 * np.sqrt(field[f"mean_var{h}"])
        )
    assert set(field.model) == set(duo.model) == set(METHODS)
    field_summary = summarize(field, ["group", "model"])
    pair_summary = summarize(duo, ["group", "model"], "pairs")
    field_seed = summarize(field, ["group", "model", "seed"])
    pair_seed = summarize(duo, ["group", "model", "seed"], "pairs")
    # The helper's denominator counts all fitted seed/layout combinations.
    for f in (field_seed, pair_seed):
        for col in ("pairs_per_fit", "issues_per_fit"):
            if col in f:
                f[col] *= len(forecasts)
    paired = observer.compute(pair_summary)
    whole = field_intervals(field, blocks, forecasts.keys())
    print(
        field_summary[field_summary.group == "network"][
            ["model", "nll", "mean_cover0", "mean_cover6"]
        ].to_string(index=False),
        flush=True,
    )
    data = {}
    for seed, path in forecasts.items():
        with np.load(path) as packet:
            data[seed] = packet["p"].astype(float), packet["s"].astype(float)
    marg, pit = marginal_intervals(blocks, y, data, np.array(BASE["scale"]))
    return dict(
        field=field_summary,
        pair=pair_summary,
        field_seed=field_seed,
        pair_seed=pair_seed,
        field_ci=whole,
        pair_ci=paired,
        field_subgroups=score_by_group(field, sample),
        marginal_ci=marg,
        pit=pit,
    )


def run(sample, y, lat, folder):
    target = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    output = evaluate(sample, target, lat, files(), STORE / "verification/law")
    for name, frame in output.items():
        table(folder / (name + ".csv"), frame)
