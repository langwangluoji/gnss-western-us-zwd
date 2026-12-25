"""Accounting identities for absolute levels and interannual changes.

There are no fitted parameters. The seasonal map for 2017 is derived before
2017, and is provided to every subsequent case using forecast month and day.
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
from difference import BANDS, matched, match_lag

HEADS = ("short", "week_west")
BASE = ("season", "fixed")


def make_calendar(issued):
    """Map overlapping forecasts to a single Jan 2 to Dec 31 (non-leap) curve."""
    assert issued.ndim == 3 and issued.shape[0] == 275 and issued.shape[-1] == 90
    assert np.array_equal(issued[1:, :, :-1], issued[:-1, :, 1:])
    daily = np.concatenate([issued[:, :, 0], issued[-1, :, 1:].T]).astype(float)
    assert len(daily) == 364 and np.isfinite(daily).all() and daily.min() >= 0
    return daily


def month_lookup(start, year):
    """Stationary reference lookup. The first forecast valid time is Jan 2."""
    if calendar.isleap(year):
        assert pd.Timestamp("2017-02-28").dayofyear - 2 == 57
        curve = np.concatenate(
            [start[:58], (start[57:58] + start[58:59]) / 2, start[58:]]
        )
    else:
        curve = start
    return np.lib.stride_tricks.sliding_window_view(curve, 90, axis=0)


def derive(paths, start, year):
    """Use archived predictions only. Verify with observations in a separate step."""
    s = paths["season"].astype(float)
    f = month_lookup(start, year)
    assert s.shape == f.shape
    if year == 2017:
        assert np.array_equal(s, f)
    out = {"season": s, "fixed": f}
    clips = []
    for k in HEADS:
        p = paths[k].astype(float)
        assert np.array_equal(p[..., 7:], s[..., 7:])
        out[k] = p
        d = p[..., :7] - s[..., :7]
        for label, increment in [("rebase", d), ("replace", p[..., :7] - f[..., :7])]:
            alt = f.copy(order="C")
            first = alt[..., :7] + increment
            alt[..., :7] = np.maximum(0.0, first)
            clips.append(
                dict(
                    model=k,
                    kind=label,
                    negative=int((first < 0).sum()),
                    early_values=first.size,
                    minimum=float(first.min()),
                    year=year,
                )
            )
            if label == "replace":
                np.testing.assert_allclose(alt[..., :7], p[..., :7], rtol=0, atol=1e-11)
            if year == 2017:
                np.testing.assert_allclose(alt, p, rtol=0, atol=1e-11)
            out[k + "_" + label] = alt
    return out, clips


def band(good, series, lo, hi):
    mask = good[..., lo - 1 : hi]
    n = mask.sum(2)

    def value(v):
        return np.sum(
            v[..., lo - 1 : hi], 2, where=mask, dtype=np.float64
        ) / np.maximum(1, n)

    t = {k: value(v) for k, v in series.items()}
    if lo <= 7 < hi:
        f = (series["obs"][..., lo - 1 : 7] * good[..., lo - 1 : 7]).sum(
            2
        ) / np.maximum(1, n)
    elif hi <= 7:
        f = t["obs"]
    else:
        f = np.zeros_like(n, dtype=float)
    return n, t, f


def masks(n, lo, hi):
    m = hi - lo + 1
    yield "standard", 5 * n >= 4 * m
    yield "complete", n == m


def eligibility(keep):
    n = keep.sum(0)
    sel = n >= 30

    def per(x):
        return np.sum(x, 0, where=keep, dtype=float)[sel] / n[sel]

    def mean(x):
        return float(per(x).mean())

    def root(x):
        return float(np.sqrt(per(x * x)).mean())

    return dict(cases=int(n[sel].sum()), sites=int(sel.sum())), mean, root


def levels(forecasts, obs, nobs, year):
    good = np.isfinite(obs) & (nobs >= 180)[None, :, None]
    values = dict(forecasts, obs=np.where(good, obs, 0.0).astype(float))
    results = []
    for name, (lo, hi) in BANDS.items():
        n, t, _ = band(good, values, lo, hi)
        for support, keep in masks(n, lo, hi):
            info, mean, root = eligibility(keep)
            y = t["obs"]
            for k in forecasts:
                error = t[k] - y
                if info["sites"]:
                    m = dict(
                        rmse=root(error),
                        mse=mean(error**2),
                        bias=mean(error),
                        mae=mean(abs(error)),
                    )
                else:
                    m = dict.fromkeys(["rmse", "mse", "bias", "mae"], np.nan)
                results.append(
                    dict(
                        **info, **m, model=k, endpoint=name, year=year, support=support
                    )
                )
    return results


def contrasts(left, right, lag):
    i, j = matched(left["year"], right["year"])
    assert np.array_equal(left["names"], right["names"])
    # For every matched date a stationary seasonal curve has precisely zero change.
    assert np.array_equal(left["fixed"][i], right["fixed"][j])
    adequate = (left["days"] >= 180) & (right["days"] >= 180)
    data = {}
    valid = None
    ii, jj = match_lag(i, j, lag)
    for k in [
        "obs",
        "season",
        *HEADS,
        *(m + "_" + s for m in HEADS for s in ["rebase", "replace"]),
    ]:
        z = np.subtract(left[k][i], right[k][j], order="C", dtype=float)
        if lag:
            z = (z[jj] - z[ii]) / 2
        else:
            z /= np.sqrt(2.0)
        if k == "obs":
            valid = np.isfinite(z) & adequate[None, :, None]
            z[~valid] = 0.0
        assert np.isfinite(z).all()
        data[k] = z
    assert valid is not None
    return valid, data


def explain(y, c, a, front, clipped, substituted, mean, root):
    """All gains are positive for lower error than zero change."""
    y2 = mean(y * y)
    cal = mean(2 * y * c - c * c)
    own = mean(2 * front * a - a * a)
    cross = mean(2 * (y - front) * a)
    increment = mean(2 * y * a - a * a)
    coupling = -2 * mean(c * a)
    forecast = c + a
    gain = mean(2 * y * forecast - forecast**2)
    c2 = mean((y - c) ** 2)
    m2 = mean((y - forecast) ** 2)
    a2 = mean((y - a) ** 2)
    assert abs(gain - (cal + increment + coupling)) < 1e-7
    assert abs(y2 - m2 - gain) < 1e-7
    assert abs(y2 - c2 - cal) < 1e-7
    assert abs(y2 - a2 - increment) < 1e-7 and abs(increment - own - cross) < 1e-7
    return dict(
        target_sq=y2,
        season_sq=c2,
        model_sq=m2,
        change_sq=a2,
        rebase_sq=mean((y - clipped) ** 2),
        replace_sq=mean((y - substituted) ** 2),
        season_term=cal,
        own=own,
        cross=cross,
        correction_term=increment,
        interaction=coupling,
        full_gain=gain,
        target_rms=root(y),
        season_rms=root(y - c),
        model_rms=root(y - forecast),
        change_rms=root(y - a),
        rebase_rms=root(y - clipped),
        replace_rms=root(y - substituted),
    )


def changes(left, right):
    results = []
    for lag in [0, 90]:
        good, z = contrasts(left, right, lag)
        for name, (lo, hi) in BANDS.items():
            n, t, front = band(good, z, lo, hi)
            y, c = t["obs"], t["season"]
            for support, keep in masks(n, lo, hi):
                info, mean, root = eligibility(keep)
                for k in HEADS:
                    a = t[k] - c
                    clipped, sub = t[k + "_rebase"], t[k + "_replace"]
                    if lo > 7:
                        assert np.max(abs(a)) < 1e-11
                        assert not np.any(clipped) and not np.any(sub)
                    if hi <= 7:
                        np.testing.assert_allclose(sub, t[k], atol=1e-9, rtol=0)
                    vals = (
                        explain(y, c, a, front, clipped, sub, mean, root)
                        if info["sites"]
                        else {}
                    )
                    results.append(
                        dict(
                            **info,
                            **vals,
                            model=k,
                            lag=lag,
                            endpoint=name,
                            support=support,
                            a=left["year"],
                            b=right["year"],
                        )
                    )
        del z
    return results
