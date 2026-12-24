"""Spatial seasonal reference with no site histories at query locations."""

import numpy as np
import pandas as pd
from daily import DAYS, HERE, LAYOUTS, OUT, SPLIT, T0, stations, timeidx
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.spatial.distance import cdist

YEAR = 365.2425
DAY = DAYS.dayofyear.to_numpy()
BANDS = {
    "D1": (1, 1),
    "D2-7": (2, 7),
    "D8-14": (8, 14),
    "D15-30": (15, 30),
    "D30": (30, 30),
    "D31-60": (31, 60),
    "D61-90": (61, 90),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
}
FRACTION = 0.8


def annual(day, k=4):
    if k == 0:
        return np.ones((*np.asarray(day).shape, 1))
    t = np.asarray(day)[..., None] * 2 * np.pi / YEAR * np.arange(1, k + 1)
    return np.concatenate([np.ones_like(t[..., :1]), np.sin(t), np.cos(t)], -1)


def trainpool():
    a = np.load(OUT / "train.npz")
    names = stations("train").iloc[a["ids"]].reset_index(drop=True)
    assert (names.station.values == a["names"]).all()
    return names, a["z"]


def devpool():
    a = np.load(OUT / "dev.npz")
    names = stations("dev")
    assert (names.station.values == a["names"]).all()
    return names, a["z"]


def ref_ids(layout):
    return pd.Index(SPLIT["fit"]).get_indexer(LAYOUTS[layout])


def xy(f):
    return f[["x", "y"]].to_numpy() / 1000.0


def geo(f, model="full"):
    x, y = xy(f).T / 1000
    h = f.height.to_numpy() / 1000
    c = np.log1p(f.coast_km.to_numpy() / 50)
    feats = {
        "const": [x * 0 + 1],
        "h": [x * 0 + 1, h],
        "trend": [x * 0 + 1, h, x, y, c],
        "full": [x * 0 + 1, h, x, y, c, h**2, h * x, h * y, y * y, x * y],
    }[model]
    return np.column_stack(feats)


def fit_cycle(z, degree=4):
    # Stations with all four quarters represented and >= two station-years.
    known = np.isfinite(z)
    ok = known.sum(0) >= 730
    quarter = pd.date_range(T0, periods=len(z)).quarter.to_numpy() - 1
    for q in range(4):
        ok &= known[quarter == q].sum(0) >= 70
    b = annual(np.arange(len(z)), degree)
    mask = known[:, ok].astype(float)
    zz = np.nan_to_num(z[:, ok].astype(float))
    A = (mask.T @ ((b[:, :, None] * b[:, None, :]).reshape(len(b), -1))).reshape(
        -1, b.shape[1], b.shape[1]
    )
    btz = zz.T @ b
    beta = np.linalg.solve(
        A + np.diag(np.r_[0.1, np.repeat(12.0, 2 * degree)]), btz[..., None]
    )[..., 0]
    r2 = (zz - b @ beta.T) ** 2 * mask
    residual = np.linalg.solve(A + np.eye(b.shape[1]) * 60, (r2.T @ b)[..., None])[
        ..., 0
    ]
    return ok, beta, residual


def kernel(u, v, config):
    dh = np.subtract.outer(u.height.values, v.height.values) / 1000.0
    d = cdist(xy(u), xy(v))
    return np.exp(-d / config["range"] - np.abs(dh) * config.get("dz", 0))


def transfer(ref, q, config):
    # Universal kriging weights for a residual field with a geographic trend.
    if config["type"] == "idw":
        a = 1 / (cdist(xy(q), xy(ref)) ** 2 + 25)
        return a / a.sum(1, keepdims=True)
    F, G = geo(ref, config["type"]), geo(q, config["type"])
    K = kernel(ref, ref, config) + np.eye(len(ref)) * config["nugget"]
    U = kernel(q, ref, config)
    fac = cho_factor(K)
    KIF = cho_solve(fac, F)
    W = cho_solve(fac, U.T).T
    return W + (G - W @ F) @ solve(
        F.T @ KIF + np.eye(F.shape[1]) * 1.0e-8, KIF.T, assume_a="pos"
    )


def candidates():
    return {
        "idw": dict(type="idw", height=2200),
        "ok": dict(type="const", range=250, nugget=0.01, height=2200),
        "uk": dict(type="trend", range=250, nugget=0.05),
        "uk3d": dict(type="trend", range=250, nugget=0.05, dz=0.5),
        "ukX": dict(type="full", range=250, nugget=0.05, dz=0.15),
        "ukShort": dict(type="trend", range=80, nugget=0.05),
        "ukSmooth": dict(type="trend", range=500, nugget=0.15),
        "ukLn": dict(type="trend", range=250, nugget=0.05, log=True),
        "ukNorm": dict(type="trend", range=250, nugget=0.05, height=2400),
        "ukXNorm": dict(type="full", range=250, nugget=0.05, height=2400),
    }


def surface(a, ref, q, config):
    w = transfer(ref, q, config)
    if "height" in config:
        w = w * np.exp(
            np.clip(
                np.subtract.outer(ref.height.values, q.height.values).T
                / config["height"],
                -1.8,
                1.8,
            )
        )
    transform = config.get("log", False)
    r = (np.log(np.maximum(5, a)) if transform else a) @ w.T
    return np.maximum(3, np.exp(r) if transform else r)


def metrics(y, p):
    e = p - y
    m = np.isfinite(y)
    n = m.sum(axis=0)
    assert np.isfinite(p[m]).all()
    keep = n > 0
    return (
        np.mean(np.sqrt(np.nansum(e[:, keep] ** 2, axis=0) / n[keep])),
        np.nanmean(e),
        np.sqrt(np.nanmean(e**2)),
    )


def compare():
    train, z = trainpool()
    dev, y = devpool()
    rows = []
    stop = timeidx("2017-01-01")
    for k in LAYOUTS:
        ids = ref_ids(k)
        assert (ids >= 0).all()
        for degree in [2, 4, 6, 8, 10, 12, 16, 24, 36]:
            ok, beta, v = fit_cycle(z[:stop, ids], degree)
            ref = train.iloc[ids[ok]]
            for yr in (2017, 2018):
                t = np.arange(timeidx(f"{yr}-01-01"), timeidx(f"{yr + 1}-01-01"))
                tval = y[t].astype(float)
                tval[:, np.isfinite(tval).sum(0) < 180] = np.nan
                a = annual(t, degree) @ beta.T
                for name, conf in candidates().items():
                    if degree > 6 and name != "uk3d":
                        continue
                    p = surface(a, ref, dev, conf)
                    rm, bias, micro = metrics(tval, p)
                    for n in (30, 90):
                        av = np.lib.stride_tricks.sliding_window_view(
                            tval - p, n, axis=0
                        )
                        valid = np.isfinite(av).sum(2)
                        avg = np.nansum(av, 2) / np.maximum(valid, 1)
                        avg[valid < FRACTION * n] = np.nan
                        v = metrics(avg, np.zeros_like(avg))[0]
                        rows.append(
                            [k, yr, degree, len(ref), name, n, rm, bias, micro, v]
                        )
    df = pd.DataFrame(
        rows,
        columns="layout year degree references method period daily_rmse bias micro mean_rmse".split(),
    )
    df.to_csv(HERE / "climate_dev.csv", index=False, float_format="%.6f")
    print(
        df.groupby(["degree", "method"])[["daily_rmse", "mean_rmse"]]
        .mean()
        .sort_values("mean_rmse")
        .round(4)
    )


if __name__ == "__main__":
    compare()
