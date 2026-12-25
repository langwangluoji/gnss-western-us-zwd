"""Explain a window-mean contrast using a partition of validation issue dates.

Each term uses the *same* observed-date denominator, station-year support and
station-level sum of RMSEs. No statistic here is used in a forecast.
"""

import numpy as np


def residuals(y, season, update, maxday):
    assert maxday in (30, 90) and y.shape == season.shape == update.shape
    y = y[..., :maxday]
    valid = np.isfinite(y)
    den = valid.sum(-1).clip(min=1)
    r = np.where(valid, y.astype(float) - season[..., :maxday], 0.0)
    v = np.where(valid, update[..., :maxday].astype(float) - season[..., :maxday], 0.0)

    def first(x):
        return x[..., :7].sum(-1) / den

    def tail(x):
        return x[..., 7:].sum(-1) / den

    return np.stack([first(r), tail(r), first(v), tail(v)], -1)


def covariance_components(values, keep, months):
    """Project onto the constant, between-month, and within-month subspaces."""
    assert values.shape == (*keep.shape, 4) and len(keep) == len(months)
    sites = keep.sum(0) > 0
    assert sites.any()
    mask = keep[:, sites]
    x = np.where(mask[..., None], values[:, sites], 0.0)
    assert np.isfinite(x).all()
    counts = mask.sum(0)
    group = np.zeros_like(x)
    for date in np.unique(months):
        ix = months == date
        group[ix] = x[ix].sum(0) / mask[ix].sum(0).clip(min=1)[:, None]
    level = x.sum(0) / counts[:, None]

    def product(p, q):
        return np.sum(p * q, axis=0, where=mask) / counts

    def parts(v):
        r, q, a, _ = np.moveaxis(v, -1, 0)
        return np.stack([product(a, 2 * r - a), 2 * product(a, q), product(a, a)])

    r, q, a, b = np.moveaxis(x, -1, 0)
    zero, week, full = [
        np.sqrt(product(f, f)) for f in (r + q, r + q - a, r + q - a - b)
    ]
    den = zero + week

    def divide(v):
        return np.divide(v, den, out=np.zeros_like(v), where=den > 1e-12)

    raw = parts(x)
    level3 = np.broadcast_to(level[None], x.shape)
    moments = [parts(v) for v in [level3, group - level3, x - group]]
    np.testing.assert_allclose(sum(moments), raw, atol=1e-10, rtol=1e-10)
    direct, cross, variance = divide(raw)
    result = dict(
        base=zero,
        early=week,
        full=full,
        early_self=direct,
        early_cross=cross,
        late_add=week - full,
        gain=zero - full,
        early_gain=zero - week,
        mean_first=level[:, 0],
        mean_later=level[:, 1],
        mean_update=level[:, 2],
        update_square=variance,
    )
    for part, t in zip(("offset", "between", "within"), moments):
        s, c, v = divide(t)
        result["self_" + part] = s
        result["cross_" + part] = c
        result["gain_" + part] = s + c
        result["square_" + part] = v
    np.testing.assert_allclose(direct + cross, result["early_gain"], atol=2e-9)
    np.testing.assert_allclose(
        result["gain"],
        sum(result["gain_" + k] for k in ("offset", "between", "within"))
        + result["late_add"],
        atol=2e-9,
    )
    return dict(
        sites=int(sites.sum()),
        records=int(mask.sum()),
        positive=int((zero > week).sum()),
        **{k: float(v.mean()) for k, v in result.items()},
    )
