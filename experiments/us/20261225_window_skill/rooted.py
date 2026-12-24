"""Exact additive identities in the units of the reported station-macro RMSE."""

import numpy as np
import pandas as pd

PARTS = ("early_self", "early_cross", "later_added", "total")
ENDPOINTS = (30, 90)


def components(y, base, forecast, keep, k, n):
    """All pieces use the full-window observed-day denominator at this issue and site."""
    assert k in (3, 7) and n in ENDPOINTS and y.shape == base.shape == forecast.shape
    assert y.shape[:2] == keep.shape and y.shape[-1] >= n
    ok = np.isfinite(y[..., :n])
    den = np.maximum(1, ok.sum(-1))
    assert np.isfinite(base[..., :n]).all() and np.isfinite(forecast[..., :n]).all()
    r = np.where(ok, y[..., :n].astype(float) - base[..., :n], 0.0)
    a = np.where(ok, forecast[..., :n].astype(float) - base[..., :n], 0.0)
    bounds = [0, k, 14, 30] + ([90] if n == 90 else [])
    residual = [r[..., i:j].sum(-1) / den for i, j in zip(bounds, bounds[1:])]
    if n == 30:
        residual.append(np.zeros_like(den, dtype=float))
    u = a[..., :k].sum(-1) / den
    v = a[..., k:].sum(-1) / den
    values = np.stack([*residual, u, v], axis=-1)
    assert np.isfinite(values).all()
    return np.where(keep[..., None], values, 0.0), keep


def terms(values):
    r, q1, q2, q3, a, b = np.moveaxis(values, -1, 0)
    e = r + (q1 + q2 + q3)
    return np.stack(
        [
            e**2,
            (e - a) ** 2,
            (e - b) ** 2,
            (e - a - b) ** 2,
            a * (2 * r - a),
            2 * a * q1,
            2 * a * q2,
            2 * a * q3,
        ],
        axis=-1,
    )


def stationwise(moments):
    """Input is a batch of non-empty per-station means. Output has identical leading axes."""
    r0, ra, rb, rf = np.moveaxis(np.sqrt(np.maximum(0.0, moments[..., :4])), -1, 0)
    den = r0 + ra
    fraction = np.divide(
        moments[..., 4:],
        den[..., None],
        where=den[..., None] > 0,
        out=np.zeros_like(moments[..., 4:]),
    )
    self_term, q1, q2, q3 = np.moveaxis(fraction, -1, 0)
    cross = q1 + q2 + q3
    after = ra - rf
    first = r0 - ra
    last = r0 - rb
    total = r0 - rf
    shapley = (first + rb - rf) / 2.0
    check = den > 1.0e-9
    if check.any():
        np.testing.assert_allclose(
            first[check], (self_term + cross)[check], atol=2.0e-8, rtol=1.0e-9
        )
    return dict(
        baseline_rmse=r0,
        model_rmse=rf,
        front_only_rmse=ra,
        tail_only_rmse=rb,
        early_self=self_term,
        early_cross=cross,
        later_added=after,
        total=total,
        cross_to_14=q1,
        cross_15_30=q2,
        cross_31_90=q3,
        first_alone=first,
        later_alone=last,
        symmetric_first=shapley,
        symmetric_later=total - shapley,
    )


def identity(values, keep):
    assert values.shape[:2] == keep.shape and values.shape[2] == 6
    if not keep.any():
        return None
    n = keep.sum(0)
    m = terms(np.where(keep[..., None], values, 0.0)).sum(0)
    summary = stationwise(m[n > 0] / n[n > 0, None])
    out = {k: float(v.mean()) for k, v in summary.items()}
    return dict(**out, sites=int((n > 0).sum()), starts=int(keep.sum()))


def replicates(values, keep, w):
    """Combine all moments within site before taking any root in each replicate."""
    n, m = keep.shape
    data = terms(np.where(keep[..., None], values, 0.0)).reshape(n, -1)
    out = []
    for i in range(0, len(w), 96):
        h = w[i : i + 96].astype(float)
        counts = h @ keep.astype(float)
        raw = (h @ data).reshape(len(h), m, -1)
        s = stationwise(raw / np.maximum(1, counts[..., None]))
        fitted = counts > 0
        assert fitted.any(1).all()
        u = np.stack([s[k] for k in PARTS], -1)
        out.append(np.sum(u * fitted[..., None], axis=1) / fitted.sum(1)[:, None])
    return np.concatenate(out, axis=0)


def same_dates(frame, cutoff, duration):
    ix = pd.DatetimeIndex(frame)
    return list(
        zip(
            *[
                (ix + pd.Timedelta(days=delta)).strftime("%m-%d")
                for delta in (0, cutoff, duration)
            ]
        )
    )


def center(parts):
    """Subtract station x seasonal-date means on the same matched observations."""
    dates = sorted(set(t for _, _, d in parts for t in d))
    order = {k: i for i, k in enumerate(dates)}
    total = np.zeros((len(order), *parts[0][0].shape[1:]), dtype=float)
    n = np.zeros(total.shape[:2], dtype=int)
    ids = []
    for v, k, d in parts:
        ix = [order[key] for key in d]
        assert len(ix) == len(set(ix)) == len(v)
        ids.append(ix)
        total[ix] += np.where(k[..., None], v, 0.0)
        n[ix] += k
    mean = total / np.maximum(1, n[..., None])
    for i, (v, k, d) in enumerate(parts):
        hit = ids[i]
        mask = k & (n[hit] >= 2)
        yield (v, mask), (v - mean[hit], mask)
