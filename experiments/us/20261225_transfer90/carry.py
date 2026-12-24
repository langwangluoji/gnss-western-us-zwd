"""Closed-form projection of early information and memory onto later window means.

All decisions use four historical, pre-assessment weather years. Forecast functions
receive only calendar fields, reference inputs, and calls to fitted networks.
"""

import itertools
import json
from functools import lru_cache
import numpy as np
import pandas as pd

from forward_test import HERE, REPORT, TRAIN, END, PRIMARY, Labels, entry, save_table
from transfer_setup import REGIONS, dump
from compare import windows
from bank import LAGS, NCHAN
from responses import GRUS

GROUPS = [(8, 14), (15, 30), (31, 60), (61, 90)]
ANCHORS = ("season", "mu", "twelve", "mean")
NEAR = ("aggregate", "fixed", "location", "adaptive", "no_prev")
MONTH = np.array([b - a + 1 for a, b in LAGS[:6]]) / 30.0
YEARS = tuple(range(TRAIN + 1, END + 1))
ARMS = {
    "early": (),
    "carry": (0,),
    "memory": (1,),
    "recent": (2,),
    "two": (0, 1),
    "three": (0, 1, 2),
    "carry_safe": (0,),
    "memory_safe": (1,),
    "three_safe": (0, 1, 2),
}
RAW = ("raw_late", "raw_postweek")


def solve_projection(moment, allowed, se=None):
    """Minimize beta' A beta - 2 beta' b on a positive simplex including zero.

    Check the minimizer on every face. An additional ridge acts on each
    feature in proportion to its second moment, so changing its units does
    not change the size of this penalty in prediction space.
    """
    a = moment[:3, :3]
    a = a + 0.25 * np.diag(np.diag(a))
    b = moment[:3, 3].copy()
    if se is not None:
        b -= se
    optimum = np.zeros(3)
    risk = 0.0
    for n in range(1, len(allowed) + 1):
        for subset in itertools.combinations(allowed, n):
            idx = np.asarray(subset)
            s = a[np.ix_(idx, idx)]
            if np.min(np.diag(s)) < 1.0e-13:
                continue
            u = np.linalg.solve(s, b[idx])
            v = np.linalg.solve(s, np.ones_like(u))
            for candidate in [u, u - v * (u.sum() - 1.0) / v.sum()]:
                if candidate.min() < -1.0e-10 or candidate.sum() > 1.0 + 1.0e-10:
                    continue
                coef = np.zeros(3)
                coef[idx] = np.maximum(0, candidate)
                value = float(coef @ a @ coef - 2 * coef @ b)
                if value < risk:
                    optimum = coef
                    risk = value
    return optimum


def projection(years):
    """years has shape weather year by lead block by 4 by 4."""
    assert len(years) >= 2
    mean = years.mean(0)
    se = years[:, :, :3, 3].std(0, ddof=1) / np.sqrt(len(years))
    return {
        arm: np.stack(
            [
                solve_projection(a, keys, s if arm.endswith("_safe") else None)
                for a, s in zip(mean, se)
            ]
        )
        for arm, keys in ARMS.items()
    }


def calendar(d, name):
    assert name in ANCHORS
    surface = (d["mu"] + d["season"] + d["twelve"]) / 3.0 if name == "mean" else d[name]
    return windows(surface)


def directions(d, near, gru, anchor):
    """Near and GRU inputs are standardized residuals of the harmonic surface."""
    forbidden = {"truth", "labels", "y", "obs", "target"}
    assert not set(d) & forbidden
    base = windows(d["mu"])
    sd = windows(d["scale"])
    c = calendar(d, anchor)
    f = np.maximum(0.0, base[:, :, :7] + sd[:, :, :7] * near)
    g = np.maximum(0.0, base + sd * gru)
    a = (f - c[:, :, :7]).mean(-1, dtype="f8")
    z = d["features"][:, :, : 6 * NCHAN : NCHAN] @ MONTH
    signals = []
    for i, j in GROUPS:
        sl = slice(i - 1, j)
        b = (g[..., sl] - c[..., sl]).mean(-1, dtype="f8")
        month = z * sd[..., sl].mean(-1, dtype="f8")
        signals.append(np.stack([a, b, month], -1))
    vectors = np.stack(signals, axis=-2)
    assert np.isfinite(vectors).all() and np.isfinite(c).all()
    return c, f, g, vectors


def trajectory(fields, arm, params=None):
    c, f, g, v = fields
    answer = c.copy()
    answer[..., :7] = f
    if arm in RAW:
        k = 30 if arm == "raw_late" else 7
        answer[..., k:] = g[..., k:]
    else:
        assert arm in ARMS
        b = np.asarray(params[arm])
        assert b.shape == (4, 3) and b.min() >= 0.0 and b.sum(1).max() <= 1.000001
        delta = (v * b).sum(-1)
        for k, (i, j) in enumerate(GROUPS):
            answer[..., i - 1 : j] += delta[..., k, None]
    return np.maximum(0.0, answer)


def covariance(fields, labels):
    c, _, _, v = fields
    out = []
    points = []
    for k, (lo, hi) in enumerate(GROUPS):
        sl = slice(lo - 1, hi)
        y = (labels.truth[..., sl] - c[..., sl]).mean(-1)
        ok = np.isfinite(y)
        ok &= (labels.n >= 180)[None] & (ok.sum(0) >= 30)[None]
        count = ok.sum(0)
        assert count.max() >= 30
        u = np.where(
            ok[..., None], np.concatenate([v[..., k, :], y[..., None]], -1), 0.0
        )
        w = ok / np.maximum(1, count) / (count > 0).sum()
        arr = u.reshape(-1, 4)
        gram = arr.T @ (arr * w.reshape(-1, 1))
        assert gram[3, 3] > 0
        out.append(gram / gram[3, 3])
        points.append([ok.sum(), (count > 0).sum(), gram[3, 3]])
    return np.stack(out), np.array(points)


def choose(annual, yr):
    d = annual[annual.year.isin(yr) & annual.source.isin(REGIONS)]
    assert set(d.source) == set(REGIONS)
    g = d.groupby(["protocol", "model"])[["near", "far"]].mean().reset_index()

    def rank(names, col):
        best = g[g.model.isin(names)].sort_values([col, "protocol", "model"]).iloc[0]
        return [best.protocol, best.model]

    return dict(
        near=rank(NEAR, "near"), long=rank(GRUS, "far"), cycle=rank(ANCHORS, "far")[1]
    )


def select_input(d):
    return {k: d[k] for k in ["mu", "scale", "season", "twelve", "features"]}


def prepared(reg, y, j, choice):
    assert y in YEARS and reg in REGIONS
    with np.load(entry(reg, y, j) / "design.npz") as u:
        d = dict(u)
    p = REPORT / reg / f"{y}_{j}"

    def read(pair):
        return np.load(p / ("_".join(pair) + ".npy"))

    a = directions(
        select_input(d), read(choice["near"]), read(choice["long"]), choice["cycle"]
    )
    return a, Labels(d)


@lru_cache(maxsize=24)
def moments(choice, yr):
    details = []
    yearly = []
    for reg in REGIONS:
        byfold = []
        for j in range(4):
            f, l = prepared(reg, yr, j, json.loads(choice))
            cov, info = covariance(f, l)
            details.append(info)
            byfold.append(cov)
        yearly.append(np.mean(byfold, axis=0))
    return np.mean(yearly, axis=0), np.stack(details)


def fit(choice, years):
    return projection(np.stack([moments(json.dumps(choice), y)[0] for y in years]))


def assess(choice, y, coefs, fold):
    rows = []
    for reg in REGIONS:
        for j in range(4):
            fields, labels = prepared(reg, y, j, choice)
            for name in [*ARMS, *RAW, "calendar"]:
                p = fields[0] if name == "calendar" else trajectory(fields, name, coefs)
                score = labels.score(p)
                rows.append(
                    score.assign(arm=name, region=reg, year=y, layout=j, fold=fold)
                )
    return pd.concat(rows, ignore_index=True)


def selection(rows):
    tab = (
        rows.groupby(["fold", "region", "year", "arm", "endpoint"])
        .rmse.mean()
        .unstack("arm")
    )
    changes = np.log(tab.div(tab["early"], axis=0))
    where = changes.index.get_level_values("endpoint").isin(PRIMARY)
    risk = changes[where].groupby(["fold", "region"]).mean()
    mean = risk.groupby("fold").mean()
    rank = mean.mean().sort_values()
    count = (risk.loc["drop"] < 0.0).sum()
    eligible = [
        k
        for k in rank.index
        if k in ARMS
        and count[k] >= 2
        and mean.loc["drop", k] < 0
        and mean.loc["past", k] < 0
    ]
    pick = eligible[0] if eligible else "early"
    return pick, eligible, rank, risk, tab


def main():
    annual = pd.read_csv(HERE / "forward_years.csv")
    individual = []
    settings = {}
    for mode in ("drop", "past"):
        for y in YEARS:
            fit_years = [v for v in YEARS if (v < y if mode == "past" else v != y)]
            if len(fit_years) < 2:
                continue
            choice = choose(annual, fit_years)
            print(mode, y, choice, flush=True)
            params = fit(choice, fit_years)
            settings[f"{mode}_{y}"] = dict(
                **choice,
                train=fit_years,
                beta={k: v.tolist() for k, v in params.items()},
            )
            individual.append(assess(choice, y, params, mode))
    observed = pd.concat(individual, ignore_index=True)
    pick, eligible, rank, risk, annual_scores = selection(observed)
    choice = choose(annual, YEARS)
    coefs = fit(choice, YEARS)
    save_table(annual_scores.reset_index(), "carry_validation", HERE)
    save_table(risk.reset_index(), "carry_risk", HERE)
    log = dict(
        **choice,
        years=list(YEARS),
        selected=pick,
        acceptable=eligible,
        aggregate=rank.to_dict(),
        beta={k: v.tolist() for k, v in coefs.items()},
        folds=settings,
    )
    dump(log, HERE / "carry_selection.json")
    print(risk.round(6).to_string())
    print(choice, pick, rank.round(6).to_dict(), flush=True)


if __name__ == "__main__":
    main()
