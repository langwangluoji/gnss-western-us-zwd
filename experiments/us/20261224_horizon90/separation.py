"""Forecast residuals about an updated reference-only seasonal surface."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from background import evaluation_set
from compare import assess, windows
from cycle_control import controls as cycles
from daily import HERE, LAYOUTS, OUT, sha
from filters import BASE_KEYS, BINS, CLOCK, EARLY, direct, eval_subset, pooled
from scipy.linalg import solve
from state import DEV, FIT, get

CSS = OUT / "calendar"
CALENDAR = {"season": (45, 1, 6), "twelve": (14, 1, 12)}
LEADS = ["D30", "D90", "D1-30", "D1-90", "D31-90"]
W = np.exp(-np.maximum(CLOCK - 3.0, 0.0) / 4.0).astype("f4")


def climatology(f, z, r, q):
    values = dict(cycles(f, z, r, q, CALENDAR))
    c = f["mu"] + values["season"] * f["scale"]
    c2 = f["mu"] + values["twelve"] * f["scale"]
    # The table is fixed through the last day of the previous calendar year.
    return dict(season=np.maximum(4.0, c), twelve=np.maximum(4.0, c2))


def slow_inputs(f):
    a = f["bank"]

    def avg(lo, hi):
        w = BINS[lo:hi] / BINS[lo:hi].sum()
        return np.einsum("...lk,l->...k", a[..., lo:hi, :], w)

    quarter = avg(0, 8)
    past = avg(8, 10)
    yr = avg(0, 10)
    month = avg(0, 6)
    # Physical interpretation: spatial departures and regional shifts can have different lifetimes.
    pair = np.stack(
        [
            quarter[..., 0] - quarter[..., 3],
            past[..., 3],
            yr[..., 0] - yr[..., 3],
            quarter[..., 3],
            month[..., 0] - month[..., 3],
            month[..., 3],
            past[..., 0] - past[..., 3],
            yr[..., 3],
            quarter[..., 4] - quarter[..., 3],
        ],
        axis=-1,
    )
    return pair.astype("f4")


def design(f):
    x = slow_inputs(f)
    y = windows(f["labels"])
    valid = np.isfinite(y).all(-1)
    Y = (y[valid] - windows(f["season"])[valid]) / windows(f["scale"])[valid]
    assert np.isfinite(Y).all()
    X = x[valid].astype(float)
    R = Y.astype(float)
    return X.T @ X, X.T @ R, len(X)


def process(job):
    yr, key = job
    f = get(yr, key)
    z, r, q, _ = evaluation_set(yr, key)
    c = climatology(f, z, r, q)
    f.update(c)
    out = CSS / f"{yr}_{key}.npz"
    params = {}
    if yr in FIT:
        A, B, n = design(f)
        params = dict(A=A, B=B, n=n)
    np.savez(out, **c, **params)
    return [yr, key, sha(out)]


def stored(yr, key):
    with np.load(CSS / f"{yr}_{key}.npz") as d:
        return {k: d[k] for k in CALENDAR}


def sufficient(years):
    n = 0
    for yr in years:
        for k in LAYOUTS:
            with np.load(CSS / f"{yr}_{k}.npz") as d:
                if n == 0:
                    a = d["A"]
                    b = d["B"]
                else:
                    a += d["A"]
                    b += d["B"]
                n += int(d["n"])
    return a / n, b / n, n


def fit_slow(stats, ix, penalty=0.015, profile="constant"):
    a, b, n = stats
    beta = np.zeros_like(b)
    if not ix:
        return beta
    coeff = solve(a[np.ix_(ix, ix)] + penalty * np.eye(len(ix)), b[ix], assume_a="pos")
    if profile == "constant":
        beta[ix] = coeff[:, 7:].mean(1, keepdims=True)
    elif profile == "smooth":
        y = np.stack(
            [coeff[:, 7:30].mean(1), coeff[:, 30:60].mean(1), coeff[:, 60:].mean(1)], -1
        )
        beta[ix] = np.stack([np.interp(CLOCK, [19.0, 45.5, 75.5], v) for v in y])
    elif profile == "direct":
        beta[ix] = coeff
    else:
        raise ValueError(profile)
    return beta


def contenders(stats):
    names = {
        "fast_only": [],
        "contrast": [0],
        "regional": [1],
        "two": [0, 1],
        "contrast_terrain": [8],
        "current_region": [3],
        "two_current": [0, 3],
        "annual": [2, 7],
        "month": [4, 5],
        "three": [0, 1, 3],
        "four": [0, 1, 3, 6],
    }
    models = {}
    for name, ix in names.items():
        models[name] = fit_slow(stats, ix)
        if name in ("contrast", "regional", "two", "three", "four"):
            models[name + "_smooth"] = fit_slow(stats, ix, profile="smooth")
            models[name + "_direct"] = fit_slow(stats, ix, profile="direct")
            models[name + "_shrink"] = fit_slow(stats, ix, penalty=0.1)
        if name in ["two", "four"]:
            models[name + "_mild"] = fit_slow(stats, ix, penalty=0.002)
    return models


def fast_linear(f, coef):
    ix = np.flatnonzero(np.any(coef, axis=1))
    x = np.concatenate([f["bank"], f["tail"]], axis=2).reshape(*f["bank"].shape[:2], -1)
    assert ix.max() < x.shape[-1]
    return np.ascontiguousarray(x[..., ix]) @ coef[ix].astype("f4")


def slow_response(f, b):
    return slow_inputs(f) @ b.astype("f4")


def compose(f, fast, offset, gate=W):
    c = windows(f["mu"])
    s = windows(f["scale"])
    ref = windows(f["season"])
    return np.maximum(0.0, gate * (c + s * fast) + (1.0 - gate) * (ref + s * offset))


def evaluate(yr):
    years = [y for y in FIT if y < yr]
    group = contenders(sufficient(years))
    coef = direct(pooled(years), end=1)
    rows = []
    for key in LAYOUTS:
        stride = 4 if yr in FIT else 1
        f = eval_subset(get(yr, key), stride)
        f.update({k: d[:, ::stride] for k, d in stored(yr, key).items()})
        x = slow_inputs(f)
        w = fast_linear(f, coef)
        rows.append(
            dict(year=yr, layout=key, name="season", **assess(f, windows(f["season"])))
        )
        for name, b in group.items():
            p = compose(f, w, x @ b.astype("f4"))
            rows.append(dict(year=yr, layout=key, name=name, **assess(f, p)))
    return rows


def summary(df):
    v = df.groupby(["name", "year"])[BASE_KEYS].mean()
    rel = np.log(v.div(v.xs("fast_only", level="name"), level="year"))
    a = rel[LEADS].mean(1)
    out = v.groupby("name").mean()
    out["score"] = a.groupby("name").mean()
    out["early"] = a[a.index.get_level_values("year") <= 2016].groupby("name").mean()
    out["later"] = a[a.index.get_level_values("year") >= 2017].groupby("name").mean()
    out["wins"] = (a < 0).groupby("name").sum()
    out["worst"] = a.groupby("name").max()
    print(out.sort_values("score").round(5).to_string())
    out.to_csv(HERE / "separated_risk.csv", float_format="%.8f")


if __name__ == "__main__":
    CSS.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with ProcessPoolExecutor(3) as pool:
        entries = []
        for item in pool.map(
            process, [(y, k) for y in FIT + DEV + [2019] for k in LAYOUTS]
        ):
            entries.append(item)
            print(item[:2], round(time.monotonic() - t, 1), flush=True)
        pd.DataFrame(entries, columns=["year", "layout", "sha256"]).to_csv(
            HERE / "calendar_digests.csv", index=False
        )
        rows = []
        for block in pool.map(evaluate, EARLY + DEV):
            print(
                "validation",
                block[0]["year"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
            rows.extend(block)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "separated_dev.csv", index=False, float_format="%.7f")
    summary(df)
