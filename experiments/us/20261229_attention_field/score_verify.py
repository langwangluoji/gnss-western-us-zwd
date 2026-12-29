"""Recompute both simultaneous families and adoption from published aggregates.

Run with Python, NumPy and pandas only. Verification does not load the private
station panel, model, GPU runtime or any other unpublished files.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / "real_results"
SEEDS = (17, 42)
MODELS = ("111", "attention", "111_C", "111_D", "attention_C", "attention_D")
ENDPOINTS = ["now"] + [f"h{i}" for i in range(1, 7)] + ["future"]


def close(x, y, tol=2e-8):
    np.testing.assert_allclose(x, y, atol=tol, rtol=1e-10, equal_nan=True)


def check_files(folder):
    manifest = json.loads((folder / "scores.json").read_bytes())
    for root, hashes in ((folder, {n + ".csv": h for n, h in manifest["tables"].items()}),
                         (HERE.parent, manifest["sources"])):
        for label, expected in hashes.items():
            path = (root / label).resolve()
            if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Invalid file {label}")
    members = manifest["receipts"]
    assert len(members) == len(MODELS) * len(SEEDS)
    for model in MODELS:
        for seed in SEEDS:
            rec = members[f"{model}_{seed}"]
            assert (rec["arm"], rec["seed"], rec["steps"]) == (model, seed, 26000)
            assert all(len(rec[k]) == 64 for k in ("lock", "weights", "dev"))
            if model not in MODELS[:2]:
                assert rec["lock"] == members["111_C_17"]["lock"]
                assert len(rec["initial"]) == len(rec["schedule"]) == 64
                assert rec["schedule"] == members[f"111_C_{seed}"]["schedule"]
                assert rec["initial"] == members[f"{model.split('_')[0]}_C_{seed}"]["initial"]
    blocks = manifest["blocks"]
    assert (blocks["days"], blocks["km"], blocks["draws"]) == (14, 200, 4096)
    return manifest, {name: pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")
                      for name in manifest["tables"]}


def effects(values):
    a = values["attention_D"] - values["attention_C"]
    g = values["111_D"] - values["111_C"]
    return {"attention_D-attention_C": a, "111_D-111_C": g,
            "attention_D-attention": values["attention_D"] - values["attention"],
            "111_D-111": values["111_D"] - values["111"],
            "interaction": a - g, "attention_D-111": values["attention_D"] - values["111"]}


def verify_family(data, ci, by_seed):
    """Independent reconstruction from six columns of paired aggregate RMSE."""
    assert data.shape == (4097, 6) and np.isfinite(data.to_numpy()).all()
    values = pd.DataFrame(effects(data))
    assert len(ci) == 6 and set(ci.name) == set(values)
    ci = ci.set_index("name").loc[values.columns]
    observed = values.iloc[0].to_numpy()
    draws = values.iloc[1:].to_numpy()
    se = draws.std(0, ddof=1)
    active = np.ptp(draws, axis=0) > 0
    close(ci.estimate, observed)
    close(ci.se, se)
    close(ci[["lo", "hi"]], np.quantile(draws, [0.025, 0.975], axis=0).T)
    assert (ci.valid_draws == 4096).all()
    for seed in SEEDS:
        close(ci[f"delta{seed}"], list(effects(by_seed[seed]).values()))
    if active.any():
        maxima = np.max(np.abs(draws[:, active] - observed[active]) / se[active], axis=1)
        crit = np.quantile(maxima, 0.95)
        close(ci.critical[active], crit, tol=1e-6)
        close(ci.sim_lo[active], observed[active] - crit * se[active])
        close(ci.sim_hi[active], observed[active] + crit * se[active])
    assert ci.loc[~active, "sim_hi"].isna().all()
    return ci


def verify_scores(tables, decision):
    detail, means, draws = tables["detail"], tables["means"], tables["draws"]
    assert len(detail) == 108 and set(detail.model) == set(MODELS) and set(detail.seed) == set(SEEDS)
    assert not detail.duplicated(["model", "layout", "seed"]).any()
    assert (detail.groupby(["model", "seed", "density"]).size() == 3).all()
    assert (detail.sites == 211).all() and (detail.n == 33214).all()
    keys = ["model", "density"]
    close(detail.future, detail[ENDPOINTS[1:7]].mean(axis=1))
    check = detail.groupby(keys).mean(numeric_only=True)
    means = means.set_index(keys).sort_index()
    np.testing.assert_array_equal(means.index.to_numpy(), check.index.to_numpy())
    close(means[check.columns.drop("seed")], check.drop(columns="seed"))
    for seed in SEEDS:
        v = detail[detail.seed == seed].groupby(keys)[ENDPOINTS].mean()
        close(means[[f"{s}{seed}" for s in ENDPOINTS]], v)
    primary = means.xs(20, level="density")
    close(primary.loc["111", "now"], 9.35685416274)
    close(primary.loc["attention", "now"], 9.72705242669)
    close(draws.loc[0, list(MODELS)], primary.loc[list(MODELS), "now"])
    ci = tables["ci"]
    now = verify_family(draws[list(MODELS)], ci.query("endpoint == 'now' and sampling == 'two_way'"),
                        {s: primary[f"now{s}"] for s in SEEDS})
    for (endpoint, sampling), cells in ci.groupby(["endpoint", "sampling"]):
        effect = effects(primary[endpoint])
        assert len(cells) == 6 and sampling in ("time", "two_way")
        close(cells.set_index("name").loc[list(effect), "estimate"], list(effect.values()))
    forecast = effects(primary.future)
    good = (now.delta17 < 0) & (now.delta42 < 0) & (now.sim_hi < 0)
    both = {b: bool(good[f"{b}_D-{b}_C"]) for b in MODELS[:2]}
    passed = []
    for name in ("111_D", "attention_D"):
        key = name + "-111"
        if good[key] and now.loc[key, "estimate"] <= -0.10 and forecast[key] <= 0.05:
            passed.append(name)
    winner = min(passed, key=primary.now.get, default="111")
    assert decision == dict(replication=both, both=all(both.values()), eligible=passed, selected=winner)
    temporal = tables["temporal"]
    assert len(temporal) == len(detail) * 6
    close(temporal.vs_persistence, temporal.forecast - temporal.persistence)
    assert (temporal.n > 0).all()
    profiles = tables["strata"]
    assert profiles.groupby(["model", "density", "group"]).records.sum().eq(33214 * 3).all()


def verify_spatial(tables):
    pairs = tables["contrast_pairs"]
    pooled = pairs.query("hi == 25 and scale == 'centred' and layout == 'pooled'")
    within = pooled.query("seed == 0").set_index("model")
    assert (pooled.records == 35938).all() and (pooled.pairs == 225).all()
    close(within.loc["111", "rmse"], 6.1768751)
    close(pairs.amplitude_ratio**2, pairs.semivariance_ratio)
    close(pairs.obs_gamma * pairs.semivariance_ratio, pairs.mean_gamma)
    nonzero = pairs.mean_gamma > 0
    y = pairs[nonzero]
    assert (y.alignment.abs() <= 1 + 1e-10).all()
    close(y.rmse**2, 2 * (y.obs_gamma + y.mean_gamma) - 4 * y.alignment * np.sqrt(y.obs_gamma * y.mean_gamma))
    members = pairs[pairs.layout != "pooled"].copy()
    members["sq"] = members.rmse**2
    for seed in (0, *SEEDS):
        group = ["model", "lo", "hi", "scale"]
        rows = members if seed == 0 else members[members.seed == seed]
        expected = np.sqrt(rows.groupby(group).sq.mean())
        actual = pairs[(pairs.layout == "pooled") & (pairs.seed == seed)].set_index(group).rmse
        close(actual.sort_index(), expected.sort_index())
    draws = tables["draws"].filter(like="near_").rename(columns=lambda x: x.removeprefix("near_"))
    close(draws.iloc[0], within.loc[draws.columns, "rmse"])
    by_seed = {s: pooled[pooled.seed == s].set_index("model").rmse for s in SEEDS}
    verify_family(draws, tables["contrast_intervals"], by_seed)
    spectra = tables["contrast_spectrum"]
    gb = ["model", "seed", "layout", "center"]
    cols = ["truth", "prediction", "mse"]
    close(spectra[spectra.band != "total"].groupby(gb)[cols].sum(),
          spectra[spectra.band == "total"].set_index(gb)[cols].sort_index())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    manifest, data = check_files(PUBLIC)
    verify_scores(data, manifest["decisions"])
    verify_spatial(data)
    print("Verified 2019 paired scores, simultaneous intervals, spectra, and decision", manifest["decisions"])
