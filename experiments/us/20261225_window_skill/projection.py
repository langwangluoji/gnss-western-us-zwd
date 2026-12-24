"""A single-parameter RMSE calibration using predicted first-week departures."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

METHODS = ("centered", "lag", "seasonal_part", "raw")
BASE = ("centered", "seasonal_part", "raw")
BANDS = ((8, 30), (31, 90))
EPS = 1e-12


def columns(days):
    phi = np.asarray(days) * (2 * np.pi / 365.2425)
    return np.column_stack(
        [np.ones(len(phi)), np.sin(phi), np.cos(phi), np.sin(2 * phi), np.cos(2 * phi)]
    )


def day_index(days):
    return pd.Timestamp("2000-01-01") + pd.to_timedelta(days, unit="D")


def features(history, year, days, current, field):
    """Exclude even the lag year when fitting the nuisance projection."""
    assert field in ("query", "pseudo")
    now = day_index(days)
    assert (now.year == year).all()
    assert history and max(history) < year and year - 1 in history
    earlier = [s for y, s in sorted(history.items()) if y <= year - 2]
    o = np.concatenate([a["days"] for a in earlier])
    values = np.concatenate([a[field] for a in earlier], axis=0)
    assert day_index(o).year.max() <= year - 2 and np.isfinite(values).all()
    basis = columns(o)
    beta = np.linalg.lstsq(basis, values, rcond=None)[0]
    bias = columns(days) @ beta
    last = history[year - 1]
    before = day_index(last["days"])
    assert (before.year == year - 1).all() and before.is_unique
    ix = before.get_indexer(now - pd.DateOffset(years=1))
    assert np.min(ix) >= 0
    delayed = last[field][ix]
    assert current.shape == delayed.shape == bias.shape
    return dict(
        raw=current, seasonal_part=bias, centered=current - bias, lag=delayed - bias
    )


def moments(x, e, ok):
    """Sufficient statistics of each site's mean squared error curve."""
    assert x.shape == e.shape == ok.shape
    n = ok.sum(axis=0)
    good = n > 0
    if not good.any():
        return np.zeros((0, 3))

    def mean(v):
        return np.where(ok, v, 0.0).sum(0)[good] / n[good]

    m = np.column_stack([mean(e * e), mean(x * e), mean(x * x)])
    assert np.isfinite(m).all()
    return m


def risk(m, b):
    ee, xe, xx = m.T
    return np.sqrt(np.maximum(ee - 2 * b * xe + b * b * xx, 0.0) + EPS)


def slope(years):
    items = [v for v in years if len(v)]
    if not items:
        return 0.0, 0.0
    m = np.concatenate(items)
    w = np.concatenate([np.full(len(v), 1.0 / len(v) / len(items)) for v in items])
    penalty = w @ (m[:, 2] / risk(m, 0.0))

    def derivative(b):
        return w @ ((m[:, 2] * b - m[:, 1]) / risk(m, b)) + b * penalty

    if len(items) < 2 or penalty < 1.0e-12:
        b = 0.0
    elif derivative(-0.5) >= 0.0:
        b = -0.5
    elif derivative(0.5) <= 0.0:
        b = 0.5
    else:
        b = brentq(derivative, -0.5, 0.5, xtol=1.0e-13)
    return float(b), float(-derivative(0.0))


def earlier_scores(history, year):
    assert history and max(history) < year
    rows = {}
    for y, d in sorted(history.items()):
        if y < min(history) + 2:
            continue
        prior = {k: v for k, v in history.items() if k < y}
        o = d["days"][:-90]
        assert day_index(d["days"]).year.max() == y
        x = features(prior, y, o, d["pseudo"][:-90], "pseudo")
        z = d["reference_obs"].astype(float)
        e = z - d["reference_calendar"]
        obs = np.isfinite(z).sum(0) >= 180
        for start, stop in BANDS:
            blocks = np.lib.stride_tricks.sliding_window_view(e[1:], 90, axis=0)[
                ..., start - 1 : stop
            ]
            good = np.isfinite(blocks)
            keep = 5 * good.sum(-1) >= 4 * (stop - start + 1)
            keep = keep & (obs & (keep.sum(0) >= 30))[None]
            error = np.nansum(blocks, axis=-1) / np.maximum(1, good.sum(-1))
            for arm in BASE:
                rows[(y, start, arm)] = (moments(x[arm], error, keep), int(keep.sum()))
    return rows


def calibrate(scores, year):
    assert not scores or max(k[0] for k in scores) < year
    beta = {}
    report = []
    for start, stop in BANDS:
        for arm in BASE:
            subset = {
                y: v
                for (y, b, a), v in scores.items()
                if a == arm and b == start and v[1] > 0
            }
            v, gradient = slope([s[0] for s in subset.values()])
            beta[arm, start] = v
            report.append(
                dict(
                    first=start,
                    last=stop,
                    signal=arm,
                    slope=v,
                    descent=gradient,
                    min_year=min(subset, default=0),
                    max_year=max(subset, default=0),
                    years=len(subset),
                    site_years=sum(len(s[0]) for s in subset.values()),
                    observations=sum(s[1] for s in subset.values()),
                )
            )
        beta["lag", start] = beta["centered", start]
    return beta, report


def updates(x, beta):
    return np.stack(
        [np.stack([x[k] * beta[k, i] for i, _ in BANDS], -1) for k in METHODS], -1
    )


def path(early, changes, name):
    """Apply the two stored additive corrections to the common daily trajectory."""
    assert changes.shape == (*early.shape[:2], len(BANDS), len(METHODS))
    p = early.astype(float)
    if name == "early":
        return p
    for j, (i, k) in enumerate(BANDS):
        p[..., i - 1 : k] += changes[..., j, METHODS.index(name), None]
    return np.maximum(p, 0.0)
