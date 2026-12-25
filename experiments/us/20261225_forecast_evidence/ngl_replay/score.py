"""Recount the public NGL-only refit without importing the historical scorer."""

import argparse
import calendar
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import H, WORK, check, read, save, setup, sha, verify_forecasts

BANDS = {
    "D1": (1, 1),
    "D2-7": (2, 7),
    "D1-7": (1, 7),
    "D8-14": (8, 14),
    "D15-30": (15, 30),
    "D30": (30, 30),
    "D31-60": (31, 60),
    "D61-90": (61, 90),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
    "D8-90": (8, 90),
    "D8-30": (8, 30),
}
MODELS = ["season", "ngl_ridge", "ngl_linear", "ngl_split"]
COLS = ["rmse", "mae", "bias", "mse", "pooled_rmse", "pooled_mae", "pooled_bias"]


def score(y, p, interval):
    a, b = interval
    patch = np.lib.stride_tricks.sliding_window_view(y[1:], 90, axis=0)[..., a - 1 : b]
    valid = np.isfinite(patch)
    length = valid.sum(-1)
    obs = length >= 0.8 * (b - a + 1)
    ok = (obs.sum(0) >= 30) & (np.isfinite(y).sum(0) >= 180)
    keep = obs & ok[None]
    diff = p[: len(patch), :, a - 1 : b].astype(float) - patch
    err = np.where(valid, diff, 0.0).sum(-1) / np.maximum(1, length)
    check(
        np.isfinite(err[keep]).all() and ok.any(),
        "No valid station or missing forecast",
    )
    r = err[keep]

    def avg(x):
        return np.where(keep, x, 0.0).sum(0)[ok] / keep.sum(0)[ok]

    return dict(
        sites=ok.sum(),
        records=len(r),
        rmse=np.sqrt(avg(err * err)).mean(),
        mae=avg(abs(err)).mean(),
        bias=avg(err).mean(),
        mse=avg(err * err).mean(),
        pooled_rmse=np.sqrt((r * r).mean()),
        pooled_mae=abs(r).mean(),
        pooled_bias=r.mean(),
    )


def recount(work):
    labels = read(work / "targets.json")
    check(sha(work / "predictions.json") == labels["forecasts"], "Prediction chain")
    fixed = verify_forecasts(work)
    check(labels["inventory"] == sha(H / "input_ngl.csv"), "Source inventory")
    rows = []
    for region, role in (("original", "sealed"), ("additional", "transfer")):
        q = work / f"observed_{role}.npz"
        check(
            sha(q) == next(v["digest"] for v in labels["series"] if v["role"] == role),
            role,
        )
        from products import properties

        with np.load(q) as f:
            np.testing.assert_array_equal(f["names"], properties(role).station)
            y = f["z"].astype(float)
            check(
                int(f["start"])
                == (np.datetime64("2022-01-01") - np.datetime64("2000-01-01")).astype(
                    int
                ),
                role,
            )
        j = 0
        for yr in range(2022, 2026):
            n = 365 + int(calendar.isleap(yr))
            case = f"{region}_{yr}_20261210_0.2"
            for m in MODELS:
                path = (
                    WORK
                    / ("forecasts" if m == "season" else "replica")
                    / case
                    / (m + ".npy")
                )
                check(path.as_posix() in fixed["files"], case)
                values = np.load(work / path, mmap_mode="r")
                check(
                    values.shape[1:] == (y.shape[1], 90) and len(values) >= n - 90, case
                )
                for tag, span in BANDS.items():
                    rows.append(
                        dict(
                            region=region,
                            year=yr,
                            model=m,
                            endpoint=tag,
                            **score(y[j : j + n], values, span),
                        )
                    )
            j += n
        check(j == len(y), region)
    raw = pd.DataFrame(rows)
    keys = ["region", "model", "endpoint"]
    agg = raw.groupby(keys)[COLS].mean()
    ref = (
        pd.read_csv(H / "evidence/windows_summary.csv")
        .set_index(keys)
        .loc[agg.index, COLS]
    )
    check(len(agg) == len(ref) == 112, "Endpoints")
    delta = (ref - agg).abs()
    check(np.isfinite(delta).all().all(), "Missing aggregates")
    raw.to_csv(
        work / "annual_scores.csv",
        index=False,
        float_format="%.10f",
        lineterminator="\n",
    )
    agg.to_csv(work / "means.csv", float_format="%.10f", lineterminator="\n")
    return dict(
        year_rows=len(rows),
        table_rows=len(agg),
        metrics=COLS,
        max_difference=float(delta.to_numpy().max()),
        max_by_metric=delta.max().to_dict(),
        identical_forecasts=sum(x["match"] for x in fixed["files"].values()),
        equal_to_printed_precision=bool((delta <= 5.1e-9).all().all()),
        annual_sha256=sha(work / "annual_scores.csv"),
        means_sha256=sha(work / "means.csv"),
        examples_equal=fixed["example_match"],
        statistics_identical=fixed["stats_match"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    w = setup(parser.parse_args().work)
    report = recount(w)
    print(report)
    save(w / "score.json", report)
