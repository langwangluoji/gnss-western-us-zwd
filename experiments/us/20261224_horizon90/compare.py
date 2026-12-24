"""Aligned forecast targets, trajectory metrics and lead-specific damped regressions."""

import numpy as np
import pandas as pd
from bank import BPATH, LAGS, NCHAN
from daily import HERE, LAYOUTS, OUT
from scipy.linalg import solve
from season import BANDS

DEV = [2017, 2018]
FIT = list(range(2006, 2017))


def open_set(yr, key):
    role = "train" if yr <= 2016 else "dev"
    with np.load(BPATH / f"{role}_{yr}_{key}.npz") as f:
        return dict(f)


def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x[1:], 90, axis=0)


def average(x, lo, hi):
    return x[..., lo - 1 : hi].mean(-1)


def aggregate(y, p, lo, hi, frac=0.8):
    valid = np.isfinite(y[..., lo - 1 : hi])
    n = valid.sum(-1)

    def av(x):
        ans = np.sum(
            np.where(valid, x[..., lo - 1 : hi], 0.0), axis=-1, dtype="f8"
        ) / np.maximum(n, 1)
        ans[n < frac * (hi - lo + 1)] = np.nan
        return ans

    return av(y), av(p)


def macro(e):
    n = np.isfinite(e).sum(axis=0)
    per_station = np.sqrt(
        np.nansum(np.square(e), axis=0, dtype="f8") / np.maximum(n, 1)
    )
    keep = (n > 0).sum(axis=0)
    result = np.where(keep > 0, per_station.sum(axis=0) / np.maximum(1, keep), np.nan)
    return result.item() if result.ndim == 0 else result


def daily_eval(f, p):
    y = windows(f["labels"])
    e = p - y
    return macro(e)


def assess(f, p):
    y = windows(f["labels"])
    assert np.isfinite(p).all() and p.shape == y.shape
    out = {}
    for name, (lo, hi) in BANDS.items():
        a, b = aggregate(y, p, lo, hi)
        out[name] = macro(a - b)
    return out


def predict_raw(f, coef):
    x = f["bank"].reshape(len(f["orig"]), len(f["stations"]), -1)
    return x @ np.asarray(coef, dtype="f4")


def prediction(f, coef=None, method="lin"):
    c = windows(f["mu"])
    s = windows(f["scale"])
    if method == "cycle":
        return c
    now = f["bank"][:, :, 0, 0, None]
    if method == "persist":
        a = f["mu"][:-90, :, None] + now * f["scale"][:-90, :, None]
        return np.maximum(0, np.broadcast_to(a, c.shape))
    if method == "anomaly":
        return np.maximum(0, c + now * s)
    delta = predict_raw(f, coef)
    return np.maximum(0, c + delta * s)


def stats(years, cache):
    if cache and cache.exists():
        return dict(np.load(cache))
    total = []
    for yr in years:
        global_stats = []
        for key in LAYOUTS:
            f = open_set(yr, key)
            y = windows(f["labels"])
            good = np.isfinite(y).all(-1)
            x = f["bank"][good].reshape(good.sum(), -1).astype("f8")
            obs = (y[good] - windows(f["mu"])[good]) / windows(f["scale"])[good]
            assert np.isfinite(x).all()
            global_stats.append((x.T @ x, x.T @ obs, len(x)))
        print(yr, sum(x[2] for x in global_stats), flush=True)
        total.append(tuple([sum(x[j] for x in global_stats) for j in range(3)]))
    res = dict(
        a=np.stack([t[0] for t in total]),
        b=np.stack([t[1] for t in total]),
        n=np.array([t[2] for t in total]),
    )
    if cache:
        np.savez(cache, **res)
    return res


def regress(stat, decay=0.0, ridge=0.01, window=10, directions=True, weights=None):
    ix = np.arange(NCHAN * len(LAGS)).reshape(len(LAGS), NCHAN)
    if window == 0:
        ix = ix[:1, :1]
    else:
        ix = ix[:window, : (NCHAN if directions else 6)]
    ix = ix.ravel()
    if weights is None:
        weights = np.ones(len(stat["a"]))
    A = np.average(stat["a"], axis=0, weights=weights)
    B = np.average(stat["b"], axis=0, weights=weights)
    n = np.average(stat["n"], weights=weights)
    X = A[np.ix_(ix, ix)] / n
    Y = B[ix, :] / n
    beta = np.zeros_like(B)
    beta[ix] = solve(X + ridge * np.eye(len(ix)), Y, assume_a="pos")
    if decay > 0:
        beta *= np.exp(-np.maximum(0, np.arange(90) - 2) / decay)
    return beta


def standard(stat):
    return dict(
        ar=regress(stat, window=0, ridge=0),
        linear=regress(stat),
        short=regress(stat, window=4),
        isotropic=regress(stat, directions=False),
        short_taper=regress(stat, window=4, decay=4),
        taper=regress(stat, decay=7),
    )


def evaluate_all(models, years=DEV):
    rows = []
    for yr in years:
        for k in LAYOUTS:
            f = open_set(yr, k)
            for name, beta in models.items():
                pred = prediction(f, beta, name)
                rows.append(dict(yr=yr, layout=k, name=name, **assess(f, pred)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    st = stats(FIT, OUT / "ols.npz")
    models = dict(cycle=None, persist=None, anomaly=None, **standard(st))
    for w in (1, 3, 5, 8, 10):
        for r in (0.0003, 0.003, 0.03, 0.3):
            models[f"lag{w}-ridge{r}"] = regress(st, ridge=r, window=w)
    df = evaluate_all(models)
    df.to_csv(HERE / "linear_dev.csv", index=False, float_format="%.7f")
    print(df.groupby("name")[list(BANDS)].mean().round(3).to_string())
