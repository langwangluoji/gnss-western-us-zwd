"""Post-January contributions. The calendar has already been fitted and is fixed."""

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.distance import cdist
from annual_surface import coast, bandwidth
from season import xy
from compare import windows

TAU = (5, 30, 90)
PERIODS = ((8, 14), (15, 30), (31, 90))
BLOCKS = ("adaptive", "fixed", "regional", "local")
LAMBDA = (1.0, 0.2, 0.05, 0.01)


def weights(ref, q, vary=True):
    """Time-invariant spatial weights. Normalize again on the observed subset."""
    d = cdist(xy(q), xy(ref))
    dh = np.abs(np.subtract.outer(q.height.values, ref.height.values)) / 1000.0
    dc = np.abs(np.subtract.outer(coast(q), coast(ref)))
    # The attenuation scale of an averaging weight is distinct from an error range.
    width = bandwidth(q, ref)[:, None] * 0.45 if vary else 112.5
    w = np.exp(-d / width - 0.55 * dh - 0.3 * dc)
    return w / w.sum(axis=1, keepdims=True)


def averages(x, w):
    assert x.ndim == w.ndim == 2 and x.shape[1] == w.shape[1]
    n = np.nan_to_num(x) @ w.T
    d = np.isfinite(x).astype(float) @ w.T
    out = []
    for tau in TAU:

        def past(u):
            return lfilter([1.0], [1.0, -np.exp(-1.0 / tau)], u, axis=0)

        # Zero departure for no information. Shrink a thin history toward the calendar.
        out.append(past(n) / (past(d) + 0.1 * tau))
    return np.stack(out, -1)


def signals(z, s, q, shift=0):
    """Compute all filters from 1 January. A 365-day shift is a diagnostic only."""
    assert z.shape[0] == s.orig[-1] + 1 and z.shape[1] == len(s.ok)
    assert shift in (0, 365, 730, 1095, 1460)
    a = z[s.cut - shift : len(z) - shift, s.ok]
    mu = s.mean_ref[: len(a)]
    sd = s.sd_ref[: len(a)]
    x = np.clip((a - mu) / sd, -4.0, 4.0)
    ids = s.orig - s.cut
    ref = s.ref
    broad = averages(x, np.ones((1, len(ref))) / len(ref))[ids]
    broad = np.broadcast_to(broad, (len(ids), len(q), len(TAU)))
    local = averages(x, weights(ref, q))[ids]
    fixed = averages(x, weights(ref, q, False))[ids]
    result = dict(
        adaptive=np.concatenate([broad, local - broad], axis=-1),
        fixed=np.concatenate([broad, fixed - broad], axis=-1),
        regional=broad,
        local=local,
    )
    assert tuple(result) == BLOCKS and all(
        np.isfinite(v).all() for v in result.values()
    )
    return result


def combine(s, coef):
    w = np.asarray(coef, dtype=float)
    assert w.ndim == 1 and np.min(w) >= -1.0e-9 and abs(w.sum() - 1.0) < 1.0e-6
    u = (s.stack().astype(float) @ w).astype("f4")
    assert np.isfinite(u).all() and u.shape == s.scale.shape
    return u


def extend(base, sd, x, beta, short=None):
    assert sd.shape == base.shape
    result = windows(base).copy()
    if short is not None:
        assert short.shape == result.shape[:2] + (7,)
        result[..., :7] = short
    assert len(beta) == len(PERIODS)
    for (lo, hi), b in zip(PERIODS, beta):
        sl = slice(lo - 1, hi)
        shift = (x @ np.asarray(b, dtype=float))[..., None]
        result[..., sl] += windows(sd)[..., sl] * shift
    return np.maximum(0.0, result)


def current(s, z, q, params, short):
    c = combine(s, params["calendar"])
    yield "calendar", c
    e = windows(c).copy()
    e[..., :7] = short
    yield "early", e
    x = signals(z, s, q)
    for name in BLOCKS:
        yield (
            ("dynamic" if name == "adaptive" else name),
            extend(c, s.scale, x[name], params["response"][name], short),
        )
    beta = params["response"]["adaptive"]
    yield "no_early", extend(c, s.scale, x["adaptive"], beta)
    past = []
    for i in (1, 2, 3, 4):
        v = signals(z, s, q, 365 * i)["adaptive"]
        past.append(v)
        if i == 1:
            yield "previous", extend(c, s.scale, v, beta, short)
    yield "history", extend(c, s.scale, np.mean(past, axis=0), beta, short)
