"""Forecast an incremental Pacific response after projecting out local history and the annual cycle."""

import numpy as np
from pacific_signal import annual, BANDS, PACIFIC

NBOX = len(PACIFIC)
AMPLITUDES = {
    "regional": (1.0, 0.0),
    "extended": (1.0, 1.0),
    "half": (1.0, 0.5),
    "twice": (1.0, 2.0),
    "remote": (0.0, 1.0),
}
RULES = (*AMPLITUDES, "delayed")


def features(x, day):
    return (x[:, :, None] * annual(day, 1)[:, None, :]).reshape(len(day), -1)


def coefficients(x, y, w, ridge):
    assert x.ndim == 2 and y.ndim == 2 and w.ndim == 1
    return np.linalg.solve((x.T * w) @ x + np.eye(x.shape[1]) * ridge, (x.T * w) @ y)


def balance(years):
    _, g, n = np.unique(years, return_inverse=True, return_counts=True)
    w = 1.0 / (n[g] * len(n))
    assert abs(w.sum() - 1) < 1.0e-8
    return w


def rms(x, w):
    return np.maximum(np.sqrt(w @ (x * x)), 0.001)


def project(x, u, y, day, years, bands):
    """Return the projections and coefficients used at issue. No intercept is added."""
    w = balance(years)
    h = annual(day, 2)
    x = features(x, day)
    nbox = 2 * NBOX if bands == 0 else NBOX
    u = features(u[:, :nbox], day)
    y = y[:, 2 * bands : 2 * bands + 2]
    tx = coefficients(h, x, w, 1.0e-10)
    tu = coefficients(h, u, w, 1.0e-10)
    ty = coefficients(h, y, w, 1.0e-10)
    x = x - h @ tx
    u = u - h @ tu
    y = y - h @ ty
    sx = rms(x, w)
    su = rms(u, w)
    x = x / sx
    u = u / su
    cross = coefficients(x, u, w, 1.0e-6)
    a = coefficients(x, y, w, 1.0)
    b = coefficients(u - x @ cross, y - x @ a, w, 2.0)
    return {
        "tx": tx,
        "tu": tu,
        "ty": ty,
        "sx": sx,
        "su": su,
        "cross": cross,
        "a": a,
        "b": b,
    }


def fit(data, sites):
    # All locations have the same reference-support criterion. Local fallback does not
    # affect the availability of a regional response.
    if not data:
        return {}, dict(starts=0, years=0, estimated=False)
    days = np.concatenate([seg.orig for _, seg in data])
    yrs = np.concatenate([np.full(len(seg.orig), yr) for yr, seg in data])
    x = np.concatenate([seg.local for _, seg in data])
    u = np.concatenate([seg.remote for _, seg in data])
    y = np.concatenate([seg.outcome for _, seg in data])
    assert x.shape[1] == sites and y.shape == (len(x), sites, 4)
    good = np.isfinite(y).all(-1)
    assert (good == good[:, :1]).all()
    use = good[:, 0]
    n = int(use.sum())
    years = int(len(np.unique(yrs[use])))
    stats = dict(starts=n, years=years, estimated=n >= 365 and years >= 2)
    if not stats["estimated"]:
        return {}, stats
    stats.update(
        first=int(days[use][0]),
        last=int(days[use][-1]),
        label_end=int(days[use][-1]) + 90,
    )
    params = {}
    for k in (0, 1):
        items = [
            project(x[use, i], u[use], y[use, i], days[use], yrs[use], k)
            for i in range(sites)
        ]
        for name in items[0]:
            params[f"{k}_{name}"] = np.array([v[name] for v in items])
    assert all(np.isfinite(a).all() for a in params.values())
    return params, stats


def predict(current, params, ids=None):
    assert current.outcome is None
    day = current.orig
    n, l, _ = current.local.shape
    if ids is None:
        ids = np.arange(l)
    assert len(ids) == l
    regional = np.zeros((n, l, len(BANDS)))
    extended = np.zeros_like(regional)
    delayed = np.zeros_like(regional)
    if not params:
        return regional, extended, delayed
    h = annual(day, 2)
    for k in (0, 1):
        nbox = 2 * NBOX if k == 0 else NBOX
        u0 = features(current.remote[:, :nbox], day)
        d0 = features(current.donor[:, :nbox], day)
        for i, j in enumerate(ids):
            p = {key[2:]: v[j] for key, v in params.items() if key.startswith(f"{k}_")}
            x = (features(current.local[:, i], day) - h @ p["tx"]) / p["sx"]

            def increment(a):
                z = (a - h @ p["tu"]) / p["su"] - x @ p["cross"]
                return z @ p["b"]

            sl = slice(2 * k, 2 * k + 2)
            regional[:, i, sl] = x @ p["a"]
            extended[:, i, sl] = increment(u0)
            delayed[:, i, sl] = increment(d0)
    return regional, extended, delayed


def extend(name, first, sd, parts):
    assert name in RULES
    assert first.shape == sd.shape and first.shape[-1] == 90
    a, b, d = parts
    assert a.shape == b.shape == d.shape == (*first.shape[:2], 4)
    if name == "delayed":
        x = a + d
    else:
        l, g = AMPLITUDES[name]
        x = l * a + g * b
    v = first.copy()
    for j, (lo, hi) in enumerate(BANDS):
        t = slice(lo - 1, hi)
        v[..., t] += sd[..., t] * x[..., j, None]
    return np.maximum(0.0, v)
