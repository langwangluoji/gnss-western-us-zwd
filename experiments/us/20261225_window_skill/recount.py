"""A direct-index cross-check of two verification releases. Run only after scoring."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for name in (
    "20261224_horizon90",
    "20261225_transfer90",
    "20261225_calendar90",
    "20261225_pacific90",
):
    sys.path.insert(0, str(HERE.parent / name))
from daily import sha, dump

FIELDS = [
    "sites",
    "records",
    "rmse",
    "mae",
    "bias",
    "mse",
    "target",
    "pooled_rmse",
    "pooled_mae",
    "pooled_bias",
]
KEYS = ["panel", "year", "model", "endpoint"]
INTERVALS = {
    "D1": (1, 1),
    "D1-7": (1, 7),
    "D30": (30, 30),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
}


def get(study):
    if study == "calendar":
        from release_calendar import require_release
        from issue_set import trials, METHODS
        from calendar_inputs import cache, HERE as folder

        require_release()
        return folder, trials(), METHODS, lambda x: cache(x, "targets"), False
    assert study == "pacific"
    from pacific_lock import released
    from pacific_issue import cases, METHODS, HERE as folder
    from pacific_inputs import pocket

    released()
    return folder, cases(), METHODS, lambda x: pocket(x, "target"), True


def read_dates(c, path, full):
    """Use actual calendar dates and archive offsets without importing the panel class."""
    jan = pd.Timestamp(year=c.year, month=1, day=1)
    days = pd.date_range(jan, f"{c.year}-12-31" if c.year < 2026 else "2026-11-30")
    tail = pd.date_range(jan, periods=len(days) + (90 if full else 0))
    start = pd.Timestamp("2000-01-01")
    with np.load(path) as s:
        dates = pd.date_range(
            start + pd.Timedelta(days=int(s["start"])), periods=len(s["z"])
        )
        y = pd.DataFrame(s["z"], index=dates, columns=s["names"])
        assert y.columns.is_unique and y.index.is_unique
    with np.load(c.path / "info.npz") as a:
        names = a["names"]
        assert set(names) == set(y.columns)
        assert np.array_equal(
            tail[:-90], start + pd.to_timedelta(a["origins"], unit="D")
        )
    v = y.loc[tail, names].to_numpy(float)
    has_year = np.isfinite(v[: len(days)]).sum(0) >= 180
    return v, has_year


def direct(y, eligible, a, b):
    """One mean per issue and station. Require 4/5 of the calendar window."""
    n = len(y) - 90
    t = np.arange(n)[:, None] + np.arange(a, b + 1)
    obs = y[t].transpose(0, 2, 1)
    good = np.isfinite(obs)
    count = good.sum(2)
    keep = 5 * count >= 4 * (b - a + 1)
    select = eligible & (keep.sum(0) >= 30)
    include = keep & select
    assert include.any()
    denominator = count[include]
    observed = np.where(good, obs, 0).sum(2)[include] / denominator
    ids = np.where(include)[1]
    m = np.bincount(ids)

    def station(value):
        return np.bincount(ids, weights=value)[m > 0] / m[m > 0]

    def score(p, method):
        if method == "persistence":
            forecasts = p[include].astype(float)
        else:
            if p.ndim == 2:
                zz = p[t].transpose(0, 2, 1)
            else:
                zz = p[:, :, a - 1 : b]
            assert zz.shape == good.shape
            forecasts = np.where(good, zz, 0).sum(2, dtype="f8")[include] / denominator
        err = forecasts - observed
        assert np.isfinite(err).all()
        mse = station(err * err)
        return dict(
            sites=int(select.sum()),
            records=len(ids),
            rmse=np.sqrt(mse).mean(),
            mae=station(np.abs(err)).mean(),
            bias=station(err).mean(),
            mse=mse.mean(),
            target=station(observed).mean(),
            pooled_rmse=np.sqrt(np.mean(err * err)),
            pooled_mae=np.abs(err).mean(),
            pooled_bias=err.mean(),
        )

    return score


def test_primary(df, reported):
    tab = reported.query(
        "family=='primary' and panel=='equal' and mode=='combined' and block==90"
    )
    assert len(tab) == 2
    a = df.query("year < 2026 and endpoint=='D31-90'").pivot(
        index=["year", "panel"], columns="model", values="rmse"
    )
    d = np.column_stack(
        [
            ((a[row.baseline] - a[row.model]).groupby("year").mean()).values
            for row in tab.itertuples()
        ]
    )
    assert d.shape == (9, 2)
    flips = np.array(list(product([-1, 1], repeat=9)))
    scale = np.linalg.norm(d, axis=0)
    stats = np.abs(
        np.stack([(d * w[:, None]).sum(0) for w in flips]) / np.maximum(scale, 1e-15)
    )
    p = (stats.max(1)[:, None] >= stats[-1] - 1.0e-12).mean(axis=0)
    np.testing.assert_allclose(tab.gain, d.mean(0), rtol=0, atol=6e-9)
    np.testing.assert_allclose(tab.flip_max_p, p, rtol=0, atol=6e-9)
    np.testing.assert_array_equal(tab.positive, (d > 0).sum(0))
    return dict(
        baselines=tab.baseline.tolist(),
        models=tab.model.tolist(),
        gains=d.mean(0).tolist(),
        maximum_p=p.tolist(),
        pairs=len(flips),
    )


def run(study):
    folder, cases, models, path, full = get(study)
    scores = folder / "evidence" / "annual.csv"
    intervals = folder / "evidence" / "primary_intervals.csv"
    archived = pd.read_csv(scores)
    recorded = []
    for c in cases:
        y, eligible = read_dates(c, path(c.region), full)
        bank = {k: np.load(c.path / (k + ".npy"), mmap_mode="r") for k in models}
        for e, (a, b) in INTERVALS.items():
            calc = direct(y, eligible, a, b)
            for key, arr in bank.items():
                recorded.append(
                    dict(
                        panel=c.region,
                        year=c.year,
                        model=key,
                        endpoint=e,
                        **calc(arr, key),
                    )
                )
        print(study, c.region, c.year, len(recorded), flush=True)
    df = pd.DataFrame(recorded)
    merged = df.merge(archived, on=KEYS, validate="one_to_one")
    assert len(merged) == len(df) == len(archived)
    diffs = {}
    for name in FIELDS:
        v = (merged[name + "_x"] - merged[name + "_y"]).abs()
        assert v.notna().all() and v.max() <= (0 if name in FIELDS[:2] else 1e-8), (
            name,
            v.max(),
        )
        diffs[name] = float(v.max())
    report = dict(
        study=study,
        files=dict(
            scores=sha(scores), primary=sha(intervals), checker=sha(Path(__file__))
        ),
        primary=test_primary(df, pd.read_csv(intervals)),
        annual_rows=len(df),
        max_abs_diff=diffs,
    )
    print(json.dumps(report, indent=2))
    dump(report, HERE / study / "recount.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=("calendar", "pacific"))
    run(ap.parse_args().study)
