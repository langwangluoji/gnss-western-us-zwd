"""Archived, closed 90-day forecasts. Run from the repository root with -B."""

import json
import os
import sys
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "20261224_horizon90"
sys.path.insert(0, str(BASE))

from daily import OUT, sha  # noqa: E402
from freeze import require_seal  # noqa: E402
from resampling import draw_blocks, simultaneous, station_stat, year_samples  # noqa: E402
from spec import Case, YEARS, PRIMARY, BANDS  # noqa: E402
from verification import Panel  # noqa: E402

SEED = 20261227
REPS = 3999
BLOCK = 90
# Extra sensitivity after seeing a near-zero lower bound in the original
# panel. The two block lengths match the released study. No decision changes.
SENSITIVITY = (30, 120)
PANELS = ("original", "additional", "balloon")
CUTS = (3, 7)
SPAN = {k: BANDS[k] for k in PRIMARY} | {"D4-7": (4, 7), "D8-37": (8, 37)}
BASELINES = ("season", "persistence", "split")
DAYS = (1, 2, 3, 4, 7, 8, 14, 30, 60, 90)
TOLERANCE = 0.05


def truncate(split, season, k):
    """Causal policy depending only on the issue-time paths."""
    if split.shape != season.shape or not 0 <= k <= split.shape[-1]:
        raise ValueError("incompatible paths or cutoff")
    return np.concatenate((split[..., :k], season[..., k:]), axis=-1)


def band_values(arr, valid):
    """Use the same observed days for all methods within each window."""
    out = []
    for lo, hi in SPAN.values():
        ix = slice(lo - 1, hi)
        mask = valid[..., ix]
        total = np.where(mask, arr[..., ix], 0).sum(axis=-1, dtype="f8")
        out.append(total / np.maximum(1, mask.sum(axis=-1)))
    return np.stack(out, axis=-1)


def window_support(panel):
    sonde = panel.case.soundings
    min_days, min_issues = (60, 10) if sonde else (180, 30)
    ok = np.stack(
        [
            panel.valid[..., lo - 1 : hi].sum(-1) >= 0.8 * (hi - lo + 1)
            for lo, hi in SPAN.values()
        ],
        axis=-1,
    )
    return ok & (panel.nobs[:, None] >= min_days) & (ok.sum(0) >= min_issues)


def evaluate(panel, preds, block=BLOCK):
    ok = window_support(panel)
    y = band_values(panel.yday, panel.valid)
    keep = ok.sum(axis=0)
    out = pd.DataFrame(
        {
            "region": panel.case.name,
            "year": panel.year,
            "endpoint": list(SPAN),
            "sites": (keep > 0).sum(0),
            "records": keep.sum(0),
        }
    )
    weights = draw_blocks(
        panel.n, block, REPS, np.random.default_rng(SEED + panel.year * 1000 + block)
    )
    runs = {}
    for method in (*BASELINES, "cut3", "cut7"):
        forecast = (
            preds[method]
            if method in preds
            else truncate(preds["split"], preds["season"], int(method[-1]))
        )
        err = band_values(forecast, panel.valid) - y
        loss = np.where(ok, err**2, 0)
        # First row reproduces the score on the unresampled panel.
        w = np.ones((1, panel.n))
        if method in ("split", "cut3", "cut7"):
            w = np.vstack([w, weights])
        s = station_stat(loss, ok, w)
        out[method] = s[0]
        runs[method] = s[1:]
    samples = np.stack([runs[f"cut{k}"] - runs["split"] for k in CUTS], axis=1)
    point = np.stack([out[f"cut{k}"] - out["split"] for k in CUTS])
    return out, point, samples


def moments(x, y, delta, valid):
    """Statistics for the full field and two orthogonal projections.

    x = inferred state anomaly, y = verifying anomaly, delta = split minus
    season. Each issue's mean is repeated on its valid sites. Thus all three
    components have the same record denominator, even with missing values.
    """
    n = valid.sum()
    assert n > 0
    count = np.maximum(1, valid.sum(axis=1, keepdims=True))
    a = np.stack((x, y, delta), axis=-1)
    assert np.isfinite(a).all() and not a[~valid].any()
    avg = np.where(valid[..., None], a.sum(1, keepdims=True) / count[..., None], 0)
    parts = {}
    for name, data in (("all", a), ("network", avg), ("contrast", a - avg)):
        c = data.reshape(-1, 3)
        mat = c.T @ c / n
        parts[name] = mat
    np.testing.assert_allclose(
        parts["network"] + parts["contrast"], parts["all"], rtol=1e-10, atol=1e-9
    )
    return parts


def remove_site_means(data, valid, groups):
    out = np.zeros_like(data)
    for g in np.unique(groups):
        i = groups == g
        w = valid[i]
        means = data[i].sum(0) / np.maximum(1, w.sum(0))[:, None]
        out[i] = np.where(w[..., None], data[i] - means, 0)
    return out


def memory(panel, preds):
    c, p, s = [preds[k] for k in BASELINES]
    # The seasonal table was fixed before Jan 1. Previous day lead 1 gives
    # the correct issue-day calendar value. Exclude Jan 1 for this audit.
    assert np.array_equal(c[:-1, :, 1:], c[1:, :, :-1])
    assert (p == p[..., :1]).all()
    x = p[1:, :, 0].astype(float) - c[:-1, :, 0]
    valid = panel.keep(daily=True)[1:]
    quarters = panel.dates[1:].quarter.to_numpy()
    rows = []
    for j in range(90):
        w = valid[..., j]
        y = panel.yday[1:, :, j] - c[1:, :, j]
        delta = s[1:, :, j].astype(float) - c[1:, :, j]
        data = np.where(w[..., None], np.stack([x, y, delta], axis=-1), 0)
        uncentered = moments(*np.moveaxis(data, -1, 0), w)
        for center, groups in (
            ("year", np.zeros_like(quarters)),
            ("quarter", quarters),
        ):
            adj = remove_site_means(data, w, groups)
            projected = moments(*np.moveaxis(adj, -1, 0), w)
            for part, mat in projected.items():
                raw = uncentered[part]
                rows.append(
                    dict(
                        region=panel.case.name,
                        year=panel.year,
                        lead=j + 1,
                        center=center,
                        part=part,
                        records=int(w.sum()),
                        memory=mat[0, 1] / np.sqrt(mat[0, 0] * mat[1, 1]),
                        x2=mat[0, 0],
                        y2=mat[1, 1],
                        xy=mat[0, 1],
                        centered_gain=2 * mat[1, 2] - mat[2, 2],
                        raw_gain=2 * raw[1, 2] - raw[2, 2],
                    )
                )
    return pd.DataFrame(rows)


def intervals(annual, points, samples, block=BLOCK):
    obs = points.mean(axis=0)
    combined = year_samples(points, samples, seed=SEED + block)["combined"]
    bounds, critical = simultaneous(obs, combined)
    mean = annual.groupby("endpoint", sort=False)[[*BASELINES, "cut3", "cut7"]].mean()
    rows = []
    for i, k in enumerate(CUTS):
        for j, ep in enumerate(SPAN):
            scores = mean.loc[ep]
            rows.append(
                dict(
                    region=annual.region.iloc[0],
                    endpoint=ep,
                    cut=k,
                    season=scores.season,
                    persistence=scores.persistence,
                    split=scores.split,
                    shortcut=scores[f"cut{k}"],
                    delta=obs[i, j],
                    sim_lo=bounds[0, i, j],
                    sim_hi=bounds[1, i, j],
                    critical=critical,
                    higher_years=int((points[:, i, j] > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def save(table, name):
    path = HERE / (name + ".csv")
    table.to_csv(path, index=False, float_format="%.9g", lineterminator="\n")
    return sha(path)


def match_primary(annual):
    old = pd.read_csv(BASE / "evidence/paired_years.csv")
    old = old[
        (old["sample"] == "pair")
        & (old.period == "main")
        & (old["mode"] == "standard")
        & old.region.isin(PANELS)
        & old.endpoint.isin(PRIMARY)
        & old.model.isin(BASELINES)
    ]
    keys = ["region", "endpoint", "year"]
    matched = old.merge(annual, on=keys, validate="many_to_one", suffixes=["_r", ""])
    assert len(matched) == len(PANELS) * len(PRIMARY) * len(YEARS) * len(BASELINES)
    for f in ("sites", "records"):
        assert (matched[f] == matched[f + "_r"]).all()
    deviations = []
    for key, grp in matched.groupby("model"):
        deviations.append(float((grp.rmse - grp[key]).abs().max()))
    assert max(deviations) < 1e-7
    return {"old_scores": len(matched), "largest_abs_mm": max(deviations)}


def main():
    release = require_seal()
    frozen = pd.read_csv(BASE / "frozen_outputs.csv").set_index("relative").sha256
    files = {}
    summaries, annuals, traces = [], [], []
    sensitivities = {b: [] for b in SENSITIVITY}
    sensitivity = []
    for group in PANELS:
        rows, pts, sims = [], [], []
        for yr in YEARS:
            case = Case(group, yr)
            for key in ("meta.npz", "persistence.npy", "season.npy", "split.npy"):
                path = case.path / key
                relative = path.relative_to(OUT).as_posix()
                files[relative] = sha(path)
                assert files[relative] == frozen.loc[relative]
            panel = Panel(case)
            forecasts = {m: panel.pred(m) for m in BASELINES}
            scores, p, draws = evaluate(panel, forecasts)
            if group == "original":
                for b in SENSITIVITY:
                    extra_scores, _, extra_draws = evaluate(panel, forecasts, b)
                    pd.testing.assert_frame_equal(extra_scores, scores)
                    sensitivities[b].append(extra_draws)
            rows.append(scores)
            pts.append(p)
            sims.append(draws)
            traces.append(memory(panel, forecasts))
            print(group, yr, flush=True)
        frame = pd.concat(rows, ignore_index=True)
        annuals.append(frame)
        summaries.append(intervals(frame, np.stack(pts), np.stack(sims)))
        if group == "original":
            for b, samples in sensitivities.items():
                extra = intervals(frame, np.stack(pts), np.stack(samples), b)
                sensitivity.append(extra.assign(block=b))
    for dest in (
        "series/sealed.npz",
        "series/transfer.npz",
        "soundings/igra_daily.csv",
    ):
        files[dest] = sha(OUT / dest)
    annual = pd.concat(annuals, ignore_index=True)
    scores = pd.concat(summaries, ignore_index=True)
    memory_all = pd.concat(traces, ignore_index=True)
    moments_mean = memory_all.groupby(
        ["region", "center", "part", "lead"], as_index=False, sort=False
    ).agg(
        {
            "records": "sum",
            **{
                k: "mean"
                for k in ("memory", "x2", "y2", "xy", "centered_gain", "raw_gain")
            },
        }
    )
    checks = match_primary(annual)
    decisions = []
    for k, frame in scores.groupby("cut"):
        upper = frame[frame.region == "original"].sim_hi.max()
        transfer = frame[frame.region != "original"].delta.max()
        decisions.append(
            dict(
                cut=int(k),
                worst_original_bound_mm=upper,
                worst_other_delta_mm=transfer,
                passed=bool(upper < TOLERANCE and transfer <= TOLERANCE),
            )
        )
    digests = {
        n: save(d, n)
        for n, d in [
            ("annual", annual),
            ("windows", scores),
            ("block_sensitivity", pd.concat(sensitivity, ignore_index=True)),
            ("memory", moments_mean),
            ("memory_years", memory_all[memory_all.lead.isin(DAYS)]),
        ]
    }
    report = dict(
        archive=release,
        seed=SEED,
        block_days=BLOCK,
        post_hoc_block_sensitivity_days=SENSITIVITY,
        draws=REPS,
        tolerance_mm=TOLERANCE,
        decisions=decisions,
        inputs=files,
        method_sha256=sha(Path(__file__)),
        plan_sha256=sha(HERE / "plan.json"),
        outputs=digests,
        **checks,
    )
    (HERE / "checks.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf8",
        newline="\n",
    )
    print(checks, decisions)


if __name__ == "__main__":
    main()
