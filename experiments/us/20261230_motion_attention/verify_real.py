"""Audit the published 2019 station and pair contrasts without private files or torch."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "real_results"
CFG = json.loads((ROOT / "real_design.json").read_bytes())
MODELS, SEEDS = CFG["models"], CFG["seeds"]
ENDPOINTS = ["now"] + [f"h{i}" for i in range(1, 7)] + ["future"]
# Construct independently of the scoring implementation, including the interaction.
EFFECTS = pd.DataFrame.from_dict(CFG["contrasts"], orient="index").fillna(0)[MODELS]


def close(a, b, tol=2e-8):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=tol)


def hashes(base, items):
    for key, value in items.items():
        path = (base / key).resolve()
        assert path.is_relative_to(base.resolve()), key
        assert hashlib.sha256(path.read_bytes()).hexdigest() == value, key


def inputs():
    info = json.loads((PUBLIC / "scores.json").read_bytes())
    hashes(ROOT.parent, info["sources"])
    hashes(PUBLIC, {k + ".csv": v for k, v in info["tables"].items()})
    block = info["blocks"]
    assert (block["days"], block["km"], block["draws"]) == (14, 200, 4096)
    runs = info["receipts"]
    assert len(runs) == 12
    for name in MODELS:
        for s in SEEDS:
            r = runs[f"{name}_{s}"]
            assert (r["arm"], r["seed"], r["steps"]) == (name, s, 26000)
            assert all(len(r[k]) == 64 for k in ("lock", "weights", "dev"))
            if name in MODELS[2:]:
                b = name.split("_")[0]
                assert r["lock"] == runs["111_U_17"]["lock"]
                assert r["schedule"] == runs[f"111_U_{s}"]["schedule"]
                assert r["initial"] == runs[f"{b}_U_{s}"]["initial"]
                assert len(r["initial"]) == len(r["schedule"]) == 64
    return info, {
        k: pd.read_csv(PUBLIC / f"{k}.csv", float_precision="round_trip")
        for k in info["tables"]
    }


def family(draws, report, points, seeds):
    """Recompute the observed vector and maximum-standardized bands from aggregate draws."""
    assert draws.shape == (4097, 6) and np.isfinite(draws.values).all()
    assert len(report) == 6 and set(report.name) == set(EFFECTS.index)
    report = report.set_index("name").loc[EFFECTS.index]
    close(draws[MODELS].iloc[0], points.loc[MODELS])
    d = draws[MODELS].to_numpy() @ EFFECTS.values.T
    mean, samples = d[0], d[1:]
    se = samples.std(0, ddof=1)
    active = np.ptp(samples, axis=0) > 0
    close(report.estimate, mean)
    close(report.se, se)
    close(report[["lo", "hi"]], np.quantile(samples, [0.025, 0.975], axis=0).T)
    assert (report.valid_draws == 4096).all()
    for s in SEEDS:
        close(report[f"delta{s}"], EFFECTS @ seeds[s].loc[MODELS])
    if active.any():
        t = np.max(abs(samples[:, active] - mean[active]) / se[active], axis=1)
        c = np.quantile(t, 0.95)
        close(report.critical[active], c, 1e-6)
        close(report.sim_lo[active], mean[active] - c * se[active])
        close(report.sim_hi[active], mean[active] + c * se[active])
    assert report.sim_hi[~active].isna().all()
    return report


def station(t, decision):
    rows = t["detail"]
    assert (
        len(rows) == 108
        and set(rows.model) == set(MODELS)
        and set(rows.seed) == set(SEEDS)
    )
    assert not rows.duplicated(["model", "layout", "seed"]).any()
    assert (rows.groupby(["model", "seed", "density"]).size() == 3).all()
    assert (rows.sites == 211).all() and (rows.n == 33214).all()
    close(rows.future, rows[ENDPOINTS[1:7]].mean(axis=1))
    keys = ["model", "density"]
    means = t["means"].set_index(keys).sort_index()
    check = rows.groupby(keys).mean(numeric_only=True).drop(columns="seed")
    assert check.index.equals(means.index)
    close(means[check.columns], check)
    for s in SEEDS:
        x = rows[rows.seed == s].groupby(keys)[ENDPOINTS].mean()
        close(means[[k + str(s) for k in ENDPOINTS]], x)
    main = means.xs(20, level="density").loc[MODELS]
    close(main.now.iloc[:2], [9.35685416274, 9.72705242669])
    ci = t["ci"]
    report = family(
        t["draws"][MODELS],
        ci.query("endpoint=='now' and sampling=='two_way'"),
        main.now,
        {s: main[f"now{s}"] for s in SEEDS},
    )
    assert len(ci) == 2 * 6 * len(ENDPOINTS)
    for (endpoint, sampling), batch in ci.groupby(["endpoint", "sampling"]):
        assert sampling in ("time", "two_way") and endpoint in ENDPOINTS
        close(
            batch.set_index("name").loc[EFFECTS.index, "estimate"],
            EFFECTS @ main[endpoint],
        )
    f = EFFECTS @ main.future
    good = (report.delta17 < 0) & (report.delta42 < 0) & (report.sim_hi < 0)
    replicated = {b: bool(good[f"{b}_S-{b}_U"]) for b in MODELS[:2]}
    eligible = []
    for b in MODELS[:2]:
        name = f"{b}_S-111"
        if good[name] and report.loc[name, "estimate"] <= -0.10 and f[name] <= 0.05:
            eligible.append(b + "_S")
    assert decision == dict(
        replication=replicated,
        both=all(replicated.values()),
        eligible=eligible,
        selected=min(eligible, key=main.now.get, default="111"),
    )
    a = t["temporal"]
    assert len(a) == 6 * len(rows) and (a.n > 0).all()
    close(a.vs_persistence, a.forecast - a.persistence)
    assert (
        t["strata"]
        .groupby(["model", "density", "group"])
        .records.sum()
        .eq(33214 * 3)
        .all()
    )


def spatial(t):
    p = t["contrast_pairs"]
    close(p.amplitude_ratio**2, p.semivariance_ratio)
    close(p.obs_gamma * p.semivariance_ratio, p.mean_gamma)
    z = p[p.mean_gamma > 0]
    assert (z.alignment.abs() <= 1 + 1e-10).all()
    close(
        z.rmse**2,
        2 * (z.obs_gamma + z.mean_gamma)
        - 4 * z.alignment * np.sqrt(z.obs_gamma * z.mean_gamma),
    )
    for s in (0, *SEEDS):
        cols = ["model", "lo", "hi", "scale"]
        a = p[(p.layout != "pooled") & ((s == 0) | (p.seed == s))]
        close(
            p[(p.layout == "pooled") & (p.seed == s)].set_index(cols).rmse.sort_index(),
            np.sqrt(a.assign(square=a.rmse**2).groupby(cols).square.mean()),
        )
    near = p.query("hi==25 and scale=='centred' and layout=='pooled'")
    assert (
        len(near) == 18 and (near.records == 35938).all() and (near.pairs == 225).all()
    )
    estimates = {s: near[near.seed == s].set_index("model").rmse for s in [0, *SEEDS]}
    close(estimates[0].loc["111"], 6.1768751)
    draws = (
        t["draws"]
        .filter(like="near_")
        .rename(columns=lambda c: c.removeprefix("near_"))
    )
    family(draws, t["contrast_intervals"], estimates[0], estimates)
    spectrum = t["contrast_spectrum"]
    group = ["model", "seed", "layout", "center"]
    cols = ["truth", "prediction", "mse"]
    close(
        spectrum[spectrum.band != "total"].groupby(group)[cols].sum(),
        spectrum[spectrum.band == "total"].set_index(group)[cols].sort_index(),
    )


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    info, tables = inputs()
    station(tables, info["decisions"])
    spatial(tables)
    print(
        "Public station, pair, resampling and decision checks passed", info["decisions"]
    )


if __name__ == "__main__":
    verify()
