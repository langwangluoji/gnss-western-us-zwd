"""Estimate time dependence from preceding reference records at the query geometry."""

import numpy as np
import pandas as pd

import transfer_setup  # noqa: F401
from daily import T0
from state import calendar
from bank import kernels, NCHAN, LAGS
from season import annual
from background import seasonals
from carry import GROUPS

BINS = ((0, 0), (1, 6), (7, 29), (30, 89), (90, 364))
CHANNELS = [0, 3]
GROUPS_X = {"joint": np.arange(10), "local": np.arange(5), "broad": np.arange(5, 10)}
LATE = ("zero", "full", "reliable", "cautious", "local", "broad", "attenuate")
NEAR = ("raw", "cut3", "lead", "lag", "context")
CLASSES = {"lead": 1, "lag": 5, "context": None}


def past_proxy(z, ref, q, cut):
    """The calendar cutoff is exclusive. All proxy outcomes predate the issue year."""
    assert (
        len(z) == cut
        and len(ref) == z.shape[1]
        and set(ref.station).isdisjoint(q.station)
    )
    eligible, beta, var = seasonals(z, cut, 4)
    days = np.arange(cut)
    std = np.sqrt(np.clip(annual(days, 2) @ var.T, 100.0, 6400.0))
    v = (z[:, eligible] - annual(days, 4) @ beta.T) / std
    w, _ = kernels(q, ref[eligible])
    m = w[:, CHANNELS, :].reshape(-1, eligible.sum()).T
    den = np.isfinite(v).astype("f4") @ m
    num = np.nan_to_num(v).astype("f4") @ m
    # At least three percent of nominal reference weight for historical fits.
    a = np.divide(num, den, out=np.full_like(num, np.nan), where=den >= 0.03)
    return a.reshape(cut, len(q), len(CHANNELS))


def paired_correlation(x, y):
    good = np.isfinite(x) & np.isfinite(y)
    n = good.sum(0)
    a, b = [np.where(good, z, 0.0).astype("f8") for z in (x, y)]
    count = np.maximum(1, n)
    num = (a * b).sum(0) - a.sum(0) * b.sum(0) / count
    var = [np.maximum(0.0, (z * z).sum(0) - z.sum(0) ** 2 / count) for z in (a, b)]
    den = np.sqrt(var[0] * var[1])
    value = np.divide(num, den, out=np.zeros_like(num), where=(n >= 5) & (den > 1.0e-8))
    return np.clip(value, -1.0, 1.0), n


def seasons(days):
    return (
        (pd.DatetimeIndex(T0 + pd.to_timedelta(days, unit="D")).month.to_numpy() % 12)
        // 3
    ).astype(int)


def memory_coefficients(v):
    """Reference autocorrelations by season, estimated from the pre-year series."""
    m = v.shape[1]
    annual_r = np.empty((m, 7))
    seasonal_r = np.empty((4, m, 7))
    season = seasons(np.arange(len(v)))
    for k in range(1, 8):
        a, b = v[:-k], v[k:]
        r, _ = paired_correlation(a, b)
        annual_r[:, k - 1] = r
        for j in range(4):
            keep = season[:-k] == j
            u, n = paired_correlation(a[keep], b[keep])
            seasonal_r[j, :, k - 1] = (u * n + 180.0 * r) / (n + 180.0)
    return annual_r, seasonal_r


def context(x, o, r, rs):
    """Build C(t,q,h) for a bounded local multiplier. No outcomes."""
    assert x.shape[2] == 220 and len(o) == len(x)
    season = seasons(o)
    m = rs[season]
    one = np.ones_like(m)
    extra = np.stack(
        [
            one,
            (m[..., :1] - 0.5) * 4.0 * one,
            (m - 0.1) * 4.0,
            (m - r[None]) * 8.0,
            (r[None, :, :1] - 0.5) * 4.0 * one,
        ],
        axis=-1,
    )
    day = x[:, :, 0]
    weather = np.stack([abs(day) - 0.8, abs(day - x[:, :, 3]) - 0.4, day], axis=-1)
    # Height, coast, local relief, slopes, local support, spacing, network height
    # mismatch, annual and semiannual clock and local variability scale.
    select = [196, 199, 200, 201, 202, 204, 209, 210, 211, 212, 214, 215, 216, 217, 219]
    h = np.concatenate([x[..., select], weather], axis=-1)
    expanded = np.broadcast_to(h[:, :, None], (*m.shape, h.shape[-1]))
    full = np.concatenate([extra, expanded], axis=-1)
    assert np.isfinite(full).all()
    return np.clip(full, -3.0, 3.0).astype("f4")


def current(x):
    bins = x[:, :, : 10 * NCHAN].reshape(*x.shape[:2], 10, NCHAN)
    values = []
    for j in CHANNELS:
        for lo, hi in BINS:
            w = np.array(
                [max(0, min(hi, b) - max(lo, a) + 1) for a, b in LAGS], dtype=float
            )
            assert w.sum() == hi - lo + 1
            values.append(bins[..., j] @ (w / w.sum()))
    return np.stack(values, -1)


def proxy_design(v, ids):
    assert ids.min() >= 364 and ids.max() + 90 < len(v)

    def cumsum(a):
        return np.concatenate(
            [np.zeros((1, *a.shape[1:])), np.cumsum(a, axis=0, dtype=float)]
        )

    z = cumsum(np.nan_to_num(v))
    count = cumsum(np.isfinite(v))

    def avg(a, b, j):
        n = count[b + 1, :, j] - count[a, :, j]
        ans = (z[b + 1, :, j] - z[a, :, j]) / np.maximum(1, n)
        ans[n < 0.8 * (b - a + 1)[:, None]] = np.nan
        return ans

    x = np.stack([avg(ids - hi, ids - lo, k) for k in range(2) for lo, hi in BINS], -1)
    y = np.stack([avg(ids + lo, ids + hi, 0) for lo, hi in GROUPS], -1)
    return x, y


def history_moments(v):
    """One Gram matrix per site and prior calendar year on complete proxy features."""
    years = range(2001, (T0 + pd.Timedelta(days=len(v))).year)
    parts = []
    available = []
    origins = [calendar(y) for y in years]
    ids = np.concatenate(origins)
    x, y = proxy_design(v, ids)
    design = np.concatenate([x, y], axis=-1)
    pos = 0
    for arr in origins:
        raw = design[pos : pos + len(arr)]
        ok = np.all(np.isfinite(raw), axis=-1)
        u = np.where(ok[..., None], raw, 0.0).transpose(1, 0, 2)
        gram = (u.transpose(0, 2, 1) @ u) / np.maximum(1, ok.sum(0))[:, None, None]
        keep = ok.sum(0) >= 90
        parts.append(np.where(keep[:, None, None], gram, 0.0))
        available.append(keep)
        pos += len(arr)
    assert pos == len(design)
    return np.stack(parts), np.stack(available)


def ridge(a, b):
    """Shape (..., p, p), (..., p, h). The small isotropic ridge handles empty sites."""
    diag = np.diagonal(a, axis1=-2, axis2=-1)
    reg = np.eye(a.shape[-1]) * (0.35 * diag + 0.01)[..., None, :]
    return np.linalg.solve(a + reg, b)


def local_maps(gram, ok, indices):
    """Cross-year reliability of a local linear proxy. Dates here are not validation data."""
    a = gram[..., indices, :][..., indices]
    b = gram[..., indices, 10:]
    n = ok.sum(0)
    count = np.maximum(1, n)[:, None, None]
    A = a.sum(0)
    B = b.sum(0)
    coeff = ridge(A / count, B / count)
    others = np.maximum(1, n[None] - ok.astype(int))[:, :, None, None]
    prev = ridge((A[None] - a) / others, (B[None] - b) / others)
    cross = (prev * b).sum(-2)
    risk = (prev * (a @ prev)).sum(-2)
    m = cross.sum(0) / count[:, :, 0]
    den = np.maximum(0.0, risk.sum(0) / count[:, :, 0])
    se = np.sqrt(
        np.where(ok[..., None], (cross - m[None]) ** 2, 0.0).sum(0)
        / np.maximum(1, (n[:, None] - 1) * n[:, None])
    )

    def shrink(value):
        return np.clip(
            np.divide(value, den, out=np.zeros_like(den), where=den > 1.0e-10), 0.0, 1.0
        )

    expand = np.zeros((len(n), 10, 4), dtype=float)
    expand[:, indices] = coeff * (n[:, None, None] >= 3)
    return expand, shrink(m), shrink(m - se)


def maps(z, ref, q, cut):
    v = past_proxy(z, ref, q, cut)
    annual_r, seasonal_r = memory_coefficients(v[:, :, 0])
    gram, ok = history_moments(v)
    full, w, w0 = local_maps(gram, ok, GROUPS_X["joint"])
    items = dict(
        full=full, reliable=full * w[:, None, :], cautious=full * w0[:, None, :]
    )
    for name in ["local", "broad"]:
        b, a, _ = local_maps(gram, ok, GROUPS_X[name])
        items[name] = b * a[:, None, :]
    return dict(
        annual=annual_r, seasonal=seasonal_r, years=ok.sum(0), reliability=w, **items
    )


def predictions(d, x):
    values = current(x)
    return {
        k: np.clip(np.einsum("tqi,qih->tqh", values, d[k]), -1.0, 1.0)
        for k in ("full", "reliable", "cautious", "local", "broad")
    }
