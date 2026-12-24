"""Test terrain-sensitive seasonal backgrounds under forward annual cutoffs."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from bank import readgeo
from daily import HERE, LAYOUTS, timeidx
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.spatial.distance import cdist
from season import annual, devpool, fit_cycle, ref_ids, trainpool, xy

CHOICES = {
    # response-scale transform, trend, horizontal range, vertical decay, coast decay, nugget
    "original": ("id", "hxyc", 250.0, 0.5, 0.0, 0.05),
    "distance_only": ("id", "", 250.0, 0.0, 0.0, 0.05),
    "height_lapse": ("exp2200", "", 250.0, 0.0, 0.0, 0.05),
    "geo": ("id", "hxyc", 250.0, 0.0, 0.0, 0.05),
    "log": ("log", "hxyc", 250.0, 0.5, 0.0, 0.05),
    "sqrt": ("sqrt", "hxyc", 250.0, 0.5, 0.0, 0.05),
    "coast": ("id", "hxyc", 250.0, 0.5, 0.30, 0.05),
    "clog": ("log", "hxyc", 250.0, 0.5, 0.30, 0.05),
    "csqrt": ("sqrt", "hxyc", 250.0, 0.5, 0.30, 0.05),
    "orography": ("sqrt", "hxycrg", 250.0, 0.5, 0.3, 0.05),
    "height2": ("id", "hxycj", 250.0, 0.5, 0.3, 0.05),
    "long": ("sqrt", "hxyc", 500.0, 0.25, 0.15, 0.08),
    "short": ("sqrt", "hxyc", 100.0, 0.6, 0.25, 0.04),
    "high_nugget": ("sqrt", "hxyc", 250.0, 0.5, 0.3, 0.15),
    "low_nugget": ("sqrt", "hxyc", 250.0, 0.5, 0.3, 0.012),
    "smoothed": ("sqrt", "hxyc", 350.0, 0.20, 0.10, 0.05),
    "linear_mixed": ("id", "hxycj", 350.0, 0.20, 0.10, 0.05),
    "lapse3000": ("exp3000", "hxyc", 250.0, 0.5, 0.3, 0.05),
}


def design(f, trend):
    xy0 = xy(f) / 1e3
    h = f.height.values / 1000
    c = np.log1p(f.coast_km.values / 50)
    pieces = {"h": h, "j": h * h, "x": xy0[:, 0], "y": xy0[:, 1], "c": c}
    if "r" in trend:
        pieces.update(r=np.log1p(f.rough.values / 200), g=f.dheight.values)
    return np.column_stack([np.ones(len(f))] + [pieces[k] for k in trend])


def weights(r, q, name):
    trans, trend, L, hd, cd, nugget = CHOICES[name]

    def covariance(a, b):
        d = cdist(xy(a), xy(b))
        h = np.abs(np.subtract.outer(a.height.values / 1000, b.height.values / 1000))
        c = np.abs(
            np.subtract.outer(
                np.log1p(a.coast_km.values / 50), np.log1p(b.coast_km.values / 50)
            )
        )
        return np.exp(-d / L - h * hd - c * cd)

    kr = cho_factor(covariance(r, r) + np.eye(len(r)) * nugget)
    W = cho_solve(kr, covariance(q, r).T).T
    A, B = design(r, trend), design(q, trend)
    u = cho_solve(kr, A)
    W += (B - W @ A) @ solve(A.T @ u + np.eye(u.shape[1]) * 1e-8, u.T, assume_a="pos")
    return W


def mapped(mu, r, q, name, w):
    trans = CHOICES[name][0]
    if trans == "sqrt":
        return np.maximum(2, np.sqrt(np.maximum(4.0, mu)) @ w.T) ** 2
    if trans == "log":
        return np.maximum(4.0, np.exp(np.log(np.maximum(4.0, mu)) @ w.T))
    if trans.startswith("exp"):
        decay = float(trans[3:])
        w = w * np.exp(np.subtract.outer(r.height.values, q.height.values).T / decay)
    return np.maximum(4.0, mu @ w.T)


def seasonals(z, cutoff, degree):
    """Fit reference mean and scale strictly before the first issue of the year."""
    good, beta, _ = fit_cycle(z[:cutoff], degree)
    m = np.isfinite(z[:cutoff, good]).astype(float)
    resid = np.nan_to_num(z[:cutoff, good] - annual(np.arange(cutoff), degree) @ beta.T)
    t = annual(np.arange(cutoff), 2)
    a = m.T @ (t[:, :, None] * t[:, None, :]).reshape(cutoff, -1)
    var = np.linalg.solve(
        a.reshape(-1, 5, 5) + np.diag([0.1, 100, 100, 100, 100]),
        ((resid * resid).T @ t)[:, :, None],
    )[:, :, 0]
    return good, beta, var


def apply(z, r, q, days, stop, degree, geometry):
    ok, b, v = seasonals(z, stop, degree)
    ref = r[ok]
    w = weights(ref, q, geometry)
    mu = annual(days, degree) @ b.T
    m = mapped(mu, ref, q, geometry, w)
    s = np.sqrt(np.clip(annual(days, 2) @ v.T, 100.0, 6400.0))
    sd = np.clip(np.exp(np.log(s) @ w.T), 10.0, 80.0)
    return ok, mu, s, m, sd


def block_score(y, p):
    good = np.isfinite(y)
    count = np.vstack([np.zeros(y.shape[1]), np.cumsum(good, axis=0)])
    err = np.vstack(
        [
            np.zeros(y.shape[1]),
            np.cumsum(np.where(good, p - y, 0.0), axis=0, dtype=float),
        ]
    )
    scores = []
    for length in [1, 30, 90]:
        n = count[length:] - count[:-length]
        e = (err[length:] - err[:-length]) / np.maximum(n, 1)
        keep = n >= length * 0.8
        eligible = keep.sum(0) > 0
        mse = np.sum(e**2 * keep, 0) / np.maximum(keep.sum(0), 1)
        scores.append(float(np.sqrt(mse[eligible]).mean()))
    return scores


def evaluation_set(yr, key, role=None):
    frame, z = trainpool()
    ref = ref_ids(key)
    r = readgeo(frame.iloc[ref].reset_index(drop=True), "train")
    if role is None:
        role = "train" if yr <= 2016 else "dev"
    b = timeidx(f"{yr}-01-01")
    end = timeidx(f"{yr + 1}-01-01")
    if role == "train":
        q = frame
        mask = (~q.physical_group.isin(r.physical_group)).values
        labels = z
    else:
        assert yr in (2017, 2018, 2019)
        q, labels = devpool()
        mask = np.ones(len(q), bool)
    if role == "train":
        mask &= np.isfinite(labels[b:end]).sum(0) >= 60
    q = readgeo(q[mask].reset_index(drop=True), role)
    assert set(r.physical_group).isdisjoint(q.physical_group)
    return z[:, ref], r, q, labels[b:end][:, mask]


def screen(args):
    yr, key = args
    z, r, q, y = evaluation_set(yr, key)
    # Limit the screen to a stable station cohort, never remove a station by error.
    mask = np.isfinite(y).sum(0) >= 180
    q = q[mask].reset_index(drop=True)
    y = y[:, mask]
    b = timeidx(f"{yr}-01-01")
    t = np.arange(b, b + len(y))
    rows = []
    for k in (2, 3, 4, 6, 8, 10, 12, 16):
        ok, beta, _ = fit_cycle(z[:b], k)
        ref = r[ok]
        a = annual(t, k) @ beta.T
        for name in CHOICES:
            if k not in (4, 8) and name not in (
                "original",
                "csqrt",
                "sqrt",
                "smoothed",
                "height2",
            ):
                continue
            u = mapped(a, ref, q, name, weights(ref, q, name))
            rm = block_score(y, u)
            rows.append([yr, key, len(q), len(ref), name, k, *rm, np.nanmean(u - y)])
    return rows


def main():
    rows = []
    years = range(2011, 2019)
    with ProcessPoolExecutor(4) as pool:
        for block in pool.map(screen, [(y, k) for y in years for k in LAYOUTS]):
            print(block[-1][:4], flush=True)
            rows.extend(block)
    df = pd.DataFrame(
        rows,
        columns="year layout nstation nref geom degree daily mean30 mean90 bias".split(),
    )
    ref = df.query('geom=="original" and degree==8')[
        ["year", "layout", "daily", "mean30", "mean90"]
    ]
    b = df.merge(ref, on=["year", "layout"], suffixes=("", "_ref"))
    b["score"] = np.mean(
        [np.log(b[c] / b[c + "_ref"]) for c in ["daily", "mean30", "mean90"]], axis=0
    )
    b.drop(columns=[x + "_ref" for x in ["daily", "mean30", "mean90"]]).to_csv(
        HERE / "background_dev.csv", index=False, float_format="%.7f"
    )
    for g in [b[b.year <= 2016], b[b.year > 2016], b]:
        print(
            g.groupby(["geom", "degree"])[["daily", "mean30", "mean90", "score"]]
            .mean()
            .sort_values("score")
            .head(8)
            .round(5)
            .to_string()
        )


if __name__ == "__main__":
    main()
