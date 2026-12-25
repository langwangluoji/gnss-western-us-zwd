"""Verify the main scores from raw arrays with independent indexing and formulas."""

from pathlib import Path

import numpy as np
import pandas as pd

from catalog import PRED, SEEDS, MAIN, FIXED, COMBINED
from domain import digest, dump
from geostatistics import FILE, MODELS
from ties import BASE as ALTERNATIVE
from resampling import FACTORIAL, PRIMARY
from release import RECEIPT


def forecasts(tag, lat):
    if tag in MAIN:
        for seed in SEEDS:
            with np.load(PRED / f"{tag}_{seed}.npz") as f:
                yield f["p"].astype(float)
    elif tag in FIXED:
        with np.load(FILE if tag in MODELS else ALTERNATIVE) as f:
            x = f[tag].astype(float)
            yield np.repeat(x[:, :, None], 7, axis=2)
    elif tag in COMBINED:
        same, kind = tag.split("_")
        for south, north in zip(
            forecasts("south_" + kind, lat), forecasts("north_" + kind, lat)
        ):
            use = (lat < 37.75) if same == "same" else (lat >= 37.75)
            yield np.where(use[None, :, None], south, north)
    else:
        raise KeyError(tag)


def station_scores(p, y, selected=None):
    result = []
    for k in range(7):
        obs = y[:, :, k]
        valid = np.isfinite(obs)
        keep = valid.sum(axis=0) >= 120
        if selected is not None:
            keep &= selected
        se = (p[:, :, k] - obs) ** 2
        result.append(
            np.mean([np.sqrt(se[valid[:, i], i].mean()) for i in np.flatnonzero(keep)])
        )
    return np.r_[result, np.mean(result[1:])]


def run(sample, y, lat, folder):
    def load(key):
        return pd.read_csv(folder / f"{key}.csv", dtype={"model": str, "name": str})

    da = load("means")
    endpoints = ["now", *[f"h{i}" for i in range(1, 7)], "future"]
    values = {}
    point = 0.0
    for tag, df in da.groupby("model"):
        groups = {"all": None, "south": lat < 37.75, "north": lat >= 37.75}
        preds = list(forecasts(tag, lat))
        for _, row in df.iterrows():
            target = row[endpoints].to_numpy(float)
            independent = np.mean(
                [station_scores(x, y, groups[row.region]) for x in preds], axis=0
            )
            point = max(point, float(np.max(np.abs(target - independent))))
            np.testing.assert_allclose(target, independent, rtol=5.0e-11, atol=5.0e-10)
            if row.region == "all":
                values[tag] = independent
    assert len(values) == 56
    persistence = load("persistence")
    for row in persistence.itertuples():
        np.testing.assert_allclose(
            row.forecast, values[row.model][row.lead], rtol=1.0e-9
        )
        np.testing.assert_allclose(row.estimate, row.forecast - row.hold, atol=1.0e-8)
    comparisons = load("mean_ci")
    current = comparisons[
        (comparisons.region == "all")
        & (comparisons.sampling == "two_way")
        & comparisons.name.isin(PRIMARY)
    ]
    effects = {}
    for k, letter in enumerate("GQH"):
        plus = [values[tag] for tag in FACTORIAL if tag[k] == "1"]
        minus = [values[tag] for tag in FACTORIAL if tag[k] == "0"]
        effects[letter] = np.mean(plus, axis=0) - np.mean(minus, axis=0)
    for other in ("attention", "kriging", "wave"):
        effects["111-" + other] = values["111"] - values[other]
    contrasts = 0.0
    for endpoint in ("now", "future"):
        sub = current[current.endpoint == endpoint]
        assert (
            set(sub.name) == set(PRIMARY) and sub.sim_lo.notna().all() and len(sub) == 6
        )
        assert sub.critical.nunique() == 1
        for row in sub.itertuples():
            calc = effects[row.name][endpoints.index(endpoint)]
            contrasts = max(contrasts, abs(float(calc - row.estimate)))
            np.testing.assert_allclose(calc, row.estimate, rtol=1.0e-9, atol=1.0e-10)
            np.testing.assert_allclose(
                np.array([row.sim_lo, row.sim_hi]),
                row.estimate + np.array([-1.0, 1.0]) * row.se * row.critical,
                atol=1.0e-8,
            )
    moment = load("moment_ci").set_index(["design", "h", "band", "name"])
    raw = load("increments")
    raw = raw[
        (raw.model == "continued") & (raw.center == "raw") & raw.design.ne("rolling")
    ]
    direct = 0.0
    for row in raw.itertuples():
        for k in (
            "observed_gamma",
            "point_gamma",
            "error_gamma",
            "projection",
            "point_corr",
            "observed_corr",
        ):
            approx = moment.loc[(row.design, row.h, row.band, k)]
            observed = getattr(row, k)
            assert approx.records == row.records
            direct = max(direct, float(abs(approx.estimate - observed)))
            np.testing.assert_allclose(
                approx.estimate, observed, rtol=1.0e-9, atol=1.0e-7
            )
    pair = load("pair")
    discrepancy = 0.0
    for k in (0, 6):
        compare = pair[pair.group == f"space{k}"]
        for row in compare.itertuples():
            key = ("space", k, "near", row.model + "_gamma")
            if key not in moment.index:
                continue
            ref = moment.loc[key]
            assert ref.records == row.pairs_per_fit
            discrepancy = max(discrepancy, float(abs(ref.estimate - row.gamma)))
            np.testing.assert_allclose(
                ref.estimate, row.gamma, rtol=3.0e-7, atol=0.0001
            )
    time = pair[pair.group == "time"].set_index("model")
    same = (
        "neural",
        "sites",
        "fixed_geometry",
        "stationary_innovation",
        "innovation",
        "local_ml",
        "support_ml",
        "broad_ml",
        "field_ml",
    )
    for key in ["nll", "rho", "gamma", "vs2", "coverage90"]:
        np.testing.assert_allclose(
            time.loc[list(same), key], time.loc["neural", key], rtol=1.0e-9, atol=1.0e-9
        )
    a = load("marginal_ci").query("name=='scaled' and sampling=='two_way'")
    b = load("tails_marginal").query("name=='gaussian' and sampling=='two_way'")
    for left, right in (
        ("nll", "nll"),
        ("crps", "crps"),
        ("coverage90", "cover90"),
        ("width90", "width90"),
        ("below_zero", "negative"),
    ):
        np.testing.assert_allclose(
            a[a.metric == left].sort_values("lead").estimate,
            b[b.metric == right].sort_values("lead").estimate,
            rtol=1.0e-8,
            atol=1.0e-9,
        )
    jt = load("field")
    tail = load("tails_field")
    for region in ("network", "south", "north"):
        x = jt[(jt.model == "field_ml") & (jt.group == region)].nll.item()
        z = tail[(tail.name == "gaussian") & (tail.group == region)].estimate.item()
        np.testing.assert_allclose(x, z, rtol=1.0e-10, atol=1.0e-10)
    assert (folder / "record_check.json").exists()
    assert (folder / "release.json").read_bytes() == RECEIPT.read_bytes()
    report = dict(
        station_estimators=len(values),
        macro_max_mm=point,
        planned_contrasts_max_mm=contrasts,
        increment_max=direct,
        pair_moment_max_mm2=discrepancy,
        matched_trajectory_models=len(same),
        audit=digest(Path(__file__)),
        tables={
            p.name: digest(p)
            for p in sorted(folder.glob("*"))
            if p.is_file() and p.name != "checks.json" and p.suffix in (".csv", ".json")
        },
    )
    dump(folder / "checks.json", report)
    print({k: v for k, v in report.items() if k != "tables"}, flush=True)
