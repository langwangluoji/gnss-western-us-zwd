"""Separate spatial contrasts from a broad annual shift in reference-station anomalies."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from compare import assess, windows
from daily import HERE, LAYOUTS, OUT
from filters import BASE_KEYS, BINS, CLOCK, EARLY, direct, eval_subset, pooled
from scipy.linalg import solve
from state import DEV, FIT, get

TARGET = OUT / "contrast"
# Averages over 0–364, 7–364, 30–364, 90–364, 0–89, 7–89, 30–89 and 180–364 days before issue.
PAST = [(0, 10), (4, 10), (6, 10), (8, 10), (0, 8), (4, 8), (6, 8), (9, 10)]
CHANNELS = [0, 1, 2, 4, 5]


def contrast(f):
    a = f["bank"]
    collect = []
    for i, j in PAST:
        w = BINS[i:j] / np.sum(BINS[i:j])
        lag = np.einsum("...lk,l->...k", a[..., i:j, :], w, optimize=False)
        # Kernel 3 has a horizontal e-folding length of 650 km.
        region = lag[..., 3:4]
        u = lag[..., CHANNELS] - region
        direction = np.stack(
            [
                lag[..., 6] - lag[..., 7],
                lag[..., 8] - lag[..., 9],
                lag[..., 10] - lag[..., 13],
                lag[..., 11] - lag[..., 12],
            ],
            -1,
        )
        collect.append(np.concatenate([region, u, direction], axis=-1))
    return np.stack(collect, axis=2).reshape(*a.shape[:2], -1)


def moments(yr):
    allparts = []
    for key in LAYOUTS:
        f = get(yr, key)
        x = contrast(f).astype(float)
        y = windows(f["labels"])
        keep = np.isfinite(y).all(-1)
        # The long response is fitted to a mean over days 8–90 in standardized coordinates.
        v = np.where(
            keep[:, :, None], (y - windows(f["mu"])) / windows(f["scale"]), 0.0
        )
        value = np.concatenate([x, v[..., 7:].mean(-1, keepdims=True), v], -1)
        g = value[keep]
        denom = np.maximum(1, keep.sum(1))
        dz = np.sum(value * keep[:, :, None], 1) / denom[:, None]
        a = g.T @ g
        b = dz.T @ (dz * denom[:, None])
        allparts.append([a, a - b, b, len(g)])
    total = {
        k: sum(r[i] for r in allparts)
        for i, k in enumerate(["all", "within", "regional", "n"])
    }
    np.savez(TARGET / f"{yr}.npz", **total)
    return int(total["n"])


def read(years):
    obj = {}
    for y in years:
        with np.load(TARGET / f"{y}.npz") as d:
            for k in d:
                obj[k] = obj.get(k, 0) + d[k]
    return {k: x / obj["n"] for k, x in obj.items() if k != "n"}


def estimate(
    stats, mode="within", lags=(0,), channels=(0, 1), reg=0.001, variable=False
):
    p = stats[mode]
    n = p.shape[0] - 91
    ids = np.arange(n).reshape(len(PAST), -1)[list(lags)][:, list(channels)].ravel()
    ix = np.ix_(ids, ids)
    coef = np.zeros((n, 90))
    full = solve(p[ix] + np.eye(len(ids)) * reg, p[ids, n:], assume_a="pos")
    coef[ids] = full[:, 1:] if variable else full[:, :1]
    return coef


def candidates(st):
    bank = {"zero": np.zeros((len(PAST) * 10, 90))}
    for name, idx in [
        ("year", 0),
        ("preweek", 1),
        ("premonth", 2),
        ("prequarter", 3),
        ("quarter", 4),
        ("old", 7),
    ]:
        bank[name + "_diff"] = estimate(st, "within", [idx], [1])
        bank[name + "_raw"] = estimate(st, "all", [idx], [1])
        bank[name + "_global"] = estimate(st, "all", [idx], [0])
    for mode in ["within", "all"]:
        x = estimate(st, mode, [0], [1, 2, 3, 4, 5])
        bank[mode + "_mixed"] = x
        bank[mode + "_mixed_h"] = estimate(
            st, mode, [0], [1, 2, 3, 4, 5], variable=True
        )
        bank[mode + "_multiscale"] = estimate(st, mode, [1, 3, 5], range(1, 6), 0.003)
        bank[mode + "_direction"] = estimate(st, mode, [1, 3, 5], range(1, 10), 0.008)
        bank[mode + "_broad_local"] = estimate(st, mode, [1, 3, 5], range(6), 0.003)
    bank["joint_annual"] = estimate(st, "all", [0], [0, 1], 0.0001)
    for w in [0.25, 0.5, 0.75]:
        bank[f"year_weight_{w}"] = w * bank["year_diff"]
    return bank


def normalized_week(f, stat):
    b = direct(stat, end=4)
    c = np.flatnonzero(np.any(b, axis=1))
    x = np.concatenate([f["bank"], f["tail"]], axis=2).reshape(*f["bank"].shape[:2], -1)
    return np.ascontiguousarray(x[..., c]) @ b[c].astype("f4")


def mix(f, week, x, b, decay=4.0, onset=3, alpha=1.0):
    g = np.exp(-np.maximum(0.0, CLOCK - onset) / decay).astype("f4")
    z = term(x, b)
    return np.maximum(
        0.0, windows(f["mu"]) + (g * week + (1.0 - g) * alpha * z) * windows(f["scale"])
    )


def term(x, b):
    j = np.flatnonzero(np.any(b, axis=1))
    return np.ascontiguousarray(x[..., j]) @ b[j].astype("f4")


def year_run(yr):
    fit = [y for y in FIT if y < min(yr, 2017)]
    st = read(fit)
    reg = pooled(fit)
    models = candidates(st)
    rows = []
    for key in LAYOUTS:
        f = eval_subset(get(yr, key), 4 if yr in FIT else 1)
        x = contrast(f)
        week = normalized_week(f, reg)
        for name, b in models.items():
            p = mix(f, week, x, b)
            ans = assess(f, p)
            rows.append(dict(year=yr, layout=key, model=name, **ans))
    return rows


def main():
    TARGET.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for yr, r in zip(FIT, pool.map(moments, FIT)):
            print(yr, r, flush=True)
        rows = []
        for item in pool.map(year_run, EARLY + DEV):
            rows.extend(item)
            print("scores", item[-1]["year"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "contrast_dev.csv", index=False, float_format="%.6f")
    mean = df.groupby(["model", "year"])[BASE_KEYS].mean()
    delta = mean.sub(mean.xs("zero", level="model"), level="year")
    rows = delta.groupby("model").mean()
    for k, v in [("early", EARLY), ("later", DEV)]:
        sub = delta[delta.index.get_level_values("year").isin(v)]
        rows[k] = sub["D31-90"].groupby("model").mean()
    rows["wins"] = (delta["D31-90"] < 0).groupby("model").sum()
    print(rows.sort_values("D31-90").round(4).to_string())
    rows.to_csv(HERE / "contrast_risk.csv", float_format="%.7f")


if __name__ == "__main__":
    main()
