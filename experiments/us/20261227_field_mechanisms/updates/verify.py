"""Aggregate-only consistency checks. No observations, weights or GPU are required."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "20261225_field_learning/evidence"


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)


def simultaneous(df, keys):
    keys = list(keys)
    x = df[df.sim_lo.notna()]
    assert set(x.name) == set(keys)
    assert len(x) == len(keys) == 4
    assert x.critical.nunique() == 1
    assert x.valid_draws.min() == 4096
    close(x.estimate - x.se * x.critical, x.sim_lo)
    close(x.estimate + x.se * x.critical, x.sim_hi)


def offset():
    fit = pd.read_csv(HERE / "offset_fit.csv")
    assert len(fit) == 16 and fit.issues.eq(366).all()
    close(fit.cross_moment - fit.covariance, fit.excess)
    v = max(0.0, np.average(fit.excess, weights=fit.issues))
    close(fit.variance, np.full(len(fit), v))
    sensitivity = [max(0.0, fit.excess[fit.fold != j].mean()) for j in range(8)]
    if v == 0:
        return
    print(
        "2024 v, and range omitting one fold in the arithmetic mean",
        round(v, 6),
        round(min(sensitivity), 6),
        round(max(sensitivity), 6),
    )
    d = pd.read_csv(HERE / "offset_scores.csv")
    assert len(d) == 26 and d.issues.eq(2676).all()
    close(d.adjusted - d.base, d.estimate)
    close(0.5 * (d.seed17_delta + d.seed42_delta), d.estimate)
    simultaneous(
        d,
        (f"{a}:{b}" for a in ("original", "scale_x") for b in ("nll", "network_crps0")),
    )
    base = pd.read_csv(OLD / "margin_network.csv")
    for label in ("original", "scale_x"):
        x = d[d.margin == label].set_index("metric")
        expected = base.query("law=='field_ml' & metric=='nll' & name==@label")
        close(x.loc["nll", "base"], expected.estimate.item())
        assert x.loc[x.index.str.contains("coverage|width"), "estimate"].min() >= 0
    x = d[d.margin == "original"].set_index("metric")
    improve = x.loc[["nll", "network_crps0"], "sim_hi"].max() < 0
    coverage = x.loc["network_coverage0"]
    print(
        "Carry original+offset forward for validation:",
        bool(improve and abs(0.9 - coverage.adjusted) < abs(0.9 - coverage.base)),
    )


def updates():
    df = pd.read_csv(HERE / "update_value.csv")
    s = df.pivot(
        index=["policy", "lead", "stratum", "replicate_records"],
        columns="name",
        values="estimate",
    ).reset_index()
    assert len(s) == 40 and (s.replicate_records > 0).all()
    close(s.gain, s.movement + 2 * s["product"])
    close(s.excess, s.gain - s["drop"])
    for _, f in s.groupby(["policy", "lead"]):
        assert len(f) == 4
        total, bins = f[f.stratum == "all"].iloc[0], f[f.stratum != "all"]
        assert bins.replicate_records.sum() == total.replicate_records
        for key in df.name.unique():
            close(total[key], np.average(bins[key], weights=bins.replicate_records))
    for title in ("conditioning", "next_hour"):
        b = pd.read_csv(OLD / f"{title}_moments.csv")
        if title == "conditioning":
            b = b[b.method == "field"].copy()
        else:
            b = b[b.model == "field"].copy()
            b["policy"] = "next"
            b["lead"] = b.lead.map({"now": 0, "h5": 5})
        for col, m in [("gain", "gain"), ("variance_drop", "drop")]:
            for row in b[b.name == col].itertuples():
                one = s[
                    (s.policy == row.policy)
                    & (s.lead == row.lead)
                    & (s.stratum == "all")
                ].iloc[0]
                close(one[m], row.estimate)


def choices():
    df = pd.read_csv(HERE / "choice_value.csv")
    assert len(df) == 44
    simultaneous(
        df,
        [
            f"{p}:8:cover:{k}:realised"
            for p in ("random", "spread")
            for k in ("high", "high-low")
        ],
    )
    u = df.set_index("name")
    b = pd.read_csv(OLD / "acquisition_scores.csv").set_index("name")
    for p in ("random", "spread"):
        for k in (1, 4, 8, 16):
            for c in ("random", "cover"):
                row = u.loc[f"{p}:{k}:{c}:all:realised"]
                old = b.loc[f"{p}:field-{c}_{k}:mse"]
                close([row.estimate, row.lo, row.hi], [-old.estimate, -old.hi, -old.lo])
        for metric in ("expected", "realised"):
            cols = [
                u.loc[f"{p}:8:cover:{g}:{metric}"]
                for g in ("high", "low", "all", "high-low")
            ]
            a, b0, all_groups, diff = cols
            close(a.estimate - b0.estimate, diff.estimate)
            close(
                a.estimate * a.replicate_records + b0.estimate * b0.replicate_records,
                all_groups.estimate * all_groups.replicate_records,
            )
    print(
        "Replace coverage at budget 8:",
        bool(df.loc[df.group == "high", "sim_lo"].dropna().min() > 0),
    )


if __name__ == "__main__":
    offset()
    updates()
    choices()
    print("All release and identity checks passed.")
