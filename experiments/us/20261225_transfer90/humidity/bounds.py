"""Exact MSE-difference range for overlapping windows with common daily scenarios."""

import numpy as np


def common(y, lo, hi):
    """Sum an N x M daily matrix over leads lo...hi, with N-90 issues."""
    assert y.ndim == 2 and len(y) > 90 and 1 <= lo <= hi <= 90
    prefix = np.zeros((len(y) + 1, y.shape[1]), "f8")
    np.cumsum(y, 0, dtype="f8", out=prefix[1:])
    n = len(y) - 90
    return prefix[hi + 1 : hi + 1 + n] - prefix[lo : lo + n]


def mean_path(x, observed, start, stop, denom):
    assert x.shape == (len(observed) - 90, observed.shape[1], 90)
    value = np.zeros_like(denom, dtype="f8")
    for h in range(start, stop + 1):
        value += np.where(observed[h : h + len(x)], x[..., h - 1], 0)
    return value / np.maximum(1, denom)


def limits(base, method, days, lo, hi, min_days=60, min_issues=10):
    """Daily observation bounds are shared by every overlapping origin at that station."""
    assert days.shape[0] == 3 and days.ndim == 3
    ok = np.isfinite(days[0])
    assert np.array_equal(ok, np.isfinite(days[1])) and np.array_equal(
        ok, np.isfinite(days[2])
    )
    assert np.all(np.diff(days[:, ok], axis=0) >= -1e-8)
    n = common(ok, lo, hi)
    valid = n * 5 >= (hi - lo + 1) * 4
    included = (valid.sum(0) >= min_issues) & (ok.sum(0) >= min_days)
    if not included.any():
        return dict(sites=0, records=0)
    valid &= included[None, :]
    w = valid / np.maximum(1, valid.sum(0))[None, :] / included.sum()
    assert abs(w.sum() - 1.0) < 1.0e-10
    b = mean_path(base, ok, lo, hi, n)
    m = mean_path(method, ok, lo, hi, n)
    # (b-y)^2-(m-y)^2 = b^2-m^2+2(m-b)y.
    const = np.sum(w * (b - m) * (b + m))
    coef = np.zeros_like(ok, dtype="f8")
    dw = 2.0 * w * (m - b) / np.maximum(1, n)
    for k in range(lo, hi + 1):
        coef[k : k + len(m)] += dw
    coef = np.where(ok, coef, 0.0)
    target = np.where(ok[None], days, 0.0)
    low = const + (coef * np.where(coef < 0, target[2], target[0])).sum()
    high = const + (coef * np.where(coef > 0, target[2], target[0])).sum()
    vals = dict(
        sites=int(included.sum()), records=int(valid.sum()), lower=low, upper=high
    )
    for k, u in zip(["dry", "half", "saturated"], target):
        y = common(u, lo, hi) / np.maximum(1, n)
        delta = np.sum(w * ((b - y) ** 2 - (m - y) ** 2))
        np.testing.assert_allclose(delta, const + (coef * u).sum(), rtol=0, atol=1e-7)
        assert low - 1.0e-7 <= delta <= high + 1.0e-7
        vals[k + "_gain"] = delta
        vals[k + "_rmse"] = np.sqrt(
            np.sum(np.where(valid, (m - y) ** 2, 0.0), axis=0)[included]
            / valid.sum(0)[included]
        ).mean()
        vals[k + "_bias"] = np.sum(w * (m - y))
    return vals
