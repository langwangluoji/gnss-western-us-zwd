"""Moment decomposition of atmospheric fields, prediction errors and issued changes."""

import numpy as np
import pandas as pd

from catalog import means
from domain import table
from forecast_pairs import geometry, LEADS
from point_analysis import eligible_mask
from resampling import ratio

CUTS = (0, 25, 50, 100, 150, 300, 600, 1000, 5000)
LAGS = (6, 12, 18, 25, 50, 75, 100, 144, 169, 288, 576, 720, 1440, 2160, 4320, 8640)
CENTERS = ("raw", "station", "station_month")
FOCUS = (
    "continued",
    "111",
    "110",
    "000",
    "still",
    "short",
    "kriging",
    "wave",
    "attention",
    "trees",
    "column_adaptive",
    "opposite_relative",
    "full_relative",
)
MEASURES = ("observed", "point", "error")


def groups(d, gap):
    for low, high in zip(CUTS, CUTS[1:]):
        yield f"km{low}_{high}", (d > low) & (d <= high)
    near = d <= 150
    yield "near", near
    yield "near_height0_250", near & (gap <= 250)
    yield "near_height250_750", near & (gap > 250) & (gap <= 750)
    yield "near_height750_up", near & (gap > 750)


def center(x, ts, scheme):
    """Diagnostic centering, never used in inference or calibration."""
    if scheme == "raw":
        return x
    result = np.empty_like(x, dtype=float)
    for h in range(7):
        if scheme == "station_month":
            labels = pd.DatetimeIndex((ts + h).astype("datetime64[h]")).month.values
        elif scheme == "station":
            labels = np.zeros(len(ts), dtype=int)
        else:
            raise ValueError(scheme)
        for label in np.unique(labels):
            ix = labels == label
            part = x[ix, :, h]
            mean = ratio(np.nansum(part, axis=0), np.isfinite(part).sum(0))
            result[ix, :, h] = part - mean[None]
    assert np.array_equal(np.isfinite(x), np.isfinite(result))
    return result


def moments(left, right, both=None):
    """Per-pair counts, sums, raw squared sums and products. Time is axis zero."""
    ok = np.isfinite(left) & np.isfinite(right) if both is None else both
    a = np.where(ok, left, 0.0)
    b = np.where(ok, right, 0.0)
    return np.stack(
        [ok.sum(0), a.sum(0), b.sum(0), (a * a).sum(0), (b * b).sum(0), (a * b).sum(0)],
        -1,
    )


def spatial(x, a, b):
    """All unordered station pairs by BLAS. Retain pair-specific available times."""
    m = np.isfinite(x).astype(float)
    v = np.nan_to_num(x)
    n = m.T @ m
    sx = v.T @ m
    ss = (v * v).T @ m
    prod = v.T @ v
    return np.stack([n[a, b], sx[a, b], sx[b, a], ss[a, b], ss[b, a], prod[a, b]], -1)


def summarize(parts, label):
    n, a, b, aa, bb, ab = parts.T
    total = n.sum()
    if not total:
        raise ValueError("Empty increment record")
    mu = (a + b).sum() / (2 * total)
    second = (aa + bb).sum() / (2 * total)
    gamma = second - ab.sum() / total
    if abs(gamma) < 1.0e-9:
        gamma = 0.0
    var = second - mu**2
    pairvar = np.sqrt((aa * n - a * a).clip(0) * (bb * n - b * b).clip(0))
    valid = (n >= 30) & (pairvar > 1.0e-5)
    separate = np.nan
    if valid.any():
        separate = ((ab * n - a * b)[valid] / pairvar[valid]).mean()
    return {
        label + "_mean": mu,
        label + "_var": var,
        label + "_gamma": gamma,
        label + "_corr": 1 - gamma / var if var > 1.0e-10 else np.nan,
        label + "_separate_corr": separate,
        label + "_separate_n": int(valid.sum()),
    }


def interpret(data):
    n = data[0][:, 0]
    info = dict(records=int(n.sum()), pairs=int((n > 0).sum()))
    for label, parts in zip(MEASURES, data):
        np.testing.assert_array_equal(n, parts[:, 0])
        info.update(summarize(parts, label))
    gy, gm, ge = [info[k + "_gamma"] for k in MEASURES]
    den = 2 * np.sqrt(max(gy * gm, 0))
    info.update(
        increment_rmse=np.sqrt(max(2 * ge, 0)),
        cosine=(gy + gm - ge) / den if den > 1.0e-9 else np.nan,
        projection=gy - gm - ge,
        increment_slope=(gy + gm - ge) / (2 * gm) if gm > 1.0e-9 else np.nan,
        semivariance_ratio=gm / gy if gy > 1.0e-9 else np.nan,
    )
    return info


def matches(ts, lag):
    _, i, j = np.intersect1d(ts + lag, ts, assume_unique=True, return_indices=True)
    assert np.all(ts[j] - ts[i] == lag)
    return i, j


def evaluate(ts, q, y, mu):
    a, b, d, gap = geometry(q)
    rows = []
    pred = np.where(np.isfinite(y), mu, np.nan).astype(float)
    assert np.array_equal(np.isfinite(y), np.isfinite(pred))
    for scheme in CENTERS:
        obs = center(y, ts, scheme)
        p = center(pred, ts, scheme)
        arrays = (obs, p, obs - p)
        for k in LEADS:
            sets = [spatial(x[:, :, k], a, b) for x in arrays]
            for tag, take in groups(d, gap):
                n = sets[0][take, 0]
                if n.sum() == 0:
                    continue
                stats = interpret([x[take] for x in sets])
                rows.append(
                    dict(
                        center=scheme,
                        design="space",
                        h=k,
                        band=tag,
                        lag=0,
                        km=np.average(d[take], weights=n),
                        dz=np.average(gap[take], weights=n),
                        **stats,
                    )
                )
        for k in range(1, 7):
            data = [moments(x[:, :, 0], x[:, :, k]) for x in arrays]
            if data[0][:, 0].sum() > 0:
                rows.append(
                    dict(
                        center=scheme,
                        design="issued",
                        h=k,
                        band="station",
                        lag=k,
                        km=0.0,
                        dz=0.0,
                        **interpret(data),
                    )
                )
        for delta in LAGS:
            i, j = matches(ts, delta)
            if len(i) == 0:
                continue
            data = [moments(x[i, :, 0], x[j, :, 0]) for x in arrays]
            if data[0][:, 0].sum() > 0:
                rows.append(
                    dict(
                        center=scheme,
                        design="rolling",
                        h=0,
                        band="station",
                        lag=delta,
                        km=0.0,
                        dz=0.0,
                        **interpret(data),
                    )
                )
    return pd.DataFrame(rows)


def run(sample, y, lat, folder):
    data = np.where(eligible_mask(y)[None], y, np.nan).astype(float)
    seeds = []
    for name in FOCUS:
        for seed, mu in means(name, lat):
            frame = evaluate(sample["ts"], sample["q"], data, mu)
            seeds.append(frame.assign(model=name, seed=seed))
        print("moments", name, flush=True)
    frame = pd.concat(seeds, ignore_index=True)
    keys = ["model", "center", "design", "h", "band", "lag"]
    summary = (
        frame.drop(columns="seed").groupby(keys, sort=False, as_index=False).mean()
    )
    table(folder / "increments.csv", summary)
    table(
        folder / "increments_seed.csv",
        frame[frame.model.isin(["continued", "111", "attention"])],
    )
    return summary
