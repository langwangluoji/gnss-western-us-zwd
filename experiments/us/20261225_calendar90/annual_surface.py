"""A reference-only calendar evaluated at arbitrary locations and future dates."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from align import fill
from background import apply, mapped, seasonals, weights
from season import annual, xy, YEAR
from separation import climatology

ORIGINAL = ("season", "twelve", "harmonic")
ADDITIONAL = (
    "unfilled",
    "common",
    "fixed_range",
    "adaptive_range",
    "no_lapse",
    "equal_years",
    "recent_years",
    "trend",
)
CALENDARS = ORIGINAL + ADDITIONAL


def bandwidth(frame, ref):
    """Geometry only. Exclude the site itself when evaluating a reference bandwidth."""
    dist = cdist(xy(frame), xy(ref))
    dist[dist < 1.0e-5] = np.inf
    d4 = np.partition(dist, 3, axis=1)[:, 3]
    return np.clip(
        (180.0 + 1.3 * d4) / (1.0 + frame.rough.to_numpy() / 500.0), 65.0, 500.0
    )


def coast(f):
    return np.log1p(f.coast_km.to_numpy() / 50.0)


def covariance(a, b, ref, vary):
    """Locally scaled exponential correlation in two horizontal dimensions."""
    la = bandwidth(a, ref) if vary else np.full(len(a), 250.0)
    lb = bandwidth(b, ref) if vary else np.full(len(b), 250.0)
    d = cdist(xy(a), xy(b))
    length = np.sqrt((la[:, None] ** 2 + lb[None, :] ** 2) / 2)
    factor = la[:, None] * lb[None, :] / length**2
    dh = np.abs(np.subtract.outer(a.height.values, b.height.values)) / 1000.0
    dc = np.abs(np.subtract.outer(coast(a), coast(b)))
    return factor * np.exp(-d / length - 0.2 * dh - 0.30 * dc)


def drift(f):
    h = f.height.to_numpy() / 1000.0
    x, y = xy(f).T / 1000.0
    c = coast(f) - 1.5
    relief = np.log1p(f.rough.to_numpy() / 200.0)
    return np.column_stack(
        [
            np.ones(len(f)),
            x,
            y,
            c,
            h,
            h * h / 2.0,
            h * x,
            h * y,
            h * c,
            relief,
            f.dheight,
            f.slope_e,
            f.slope_n,
        ]
    )


def geography(r, q, vary=True):
    """Penalized drift plus residual kriging of the reduced square-root field."""
    assert len(r) >= 10 and set(r.station).isdisjoint(q.station)
    K = covariance(r, r, r, vary) + np.eye(len(r)) * 0.05
    U = covariance(q, r, r, vary)
    A, B = drift(r), drift(q)
    reg = np.array([1.0e-8] * 4 + [0.05, 0.35, 0.35, 0.35, 0.35, 0.8, 0.8, 3.0, 3.0])
    fac = cho_factor(K)
    Z = cho_solve(fac, A)
    W = cho_solve(fac, U.T).T
    return W + (B - W @ A) @ cho_solve(cho_factor(A.T @ Z + np.diag(reg)), Z.T)


def reduce_transfer(mu, r, q, w, prior=True):
    s = np.sqrt(np.maximum(mu, 4.0))
    if prior:
        w = w * np.exp((r.height.values[None, :] - q.height.values[:, None]) / 5400.0)
    return np.maximum(s @ w.T, 2.0) ** 2


def smooth(y, seen, times, days, prior, cut, half=7.0, slope=False):
    """Estimate a calendar. The trend variant uses an explicit ridge on mm per year."""
    assert len(times) == len(y) and times[-1] < cut <= days[0]
    a = annual(times, 4)
    b = annual(days, 4)
    age = (times - cut) / YEAR
    w = seen.astype(float)
    if half is not None:
        w = w * np.exp2(age / half)[:, None]
    target = np.where(seen, y, 0.0)
    assert np.isfinite(target).all() and np.isfinite(prior).all()
    if slope:
        a = np.c_[a, age]
        b = np.c_[b, (days - cut) / YEAR]
        prior = np.c_[prior, np.zeros(len(prior))]
    dim = a.shape[1]
    weak = np.full(dim, 45.0)
    rough = np.zeros(dim)
    rough[1:9] = 1.5 * np.tile(np.arange(1, 5) ** 4, 2)
    if slope:
        weak[-1] = 15000.0
    xx = (w.T @ (a[:, :, None] * a[:, None, :]).reshape(len(a), -1)).reshape(
        -1, dim, dim
    )
    xy0 = (w * target).T @ a
    coef = np.linalg.solve(xx + np.diag(weak + rough), (xy0 + prior * weak)[..., None])[
        ..., 0
    ]
    return np.maximum(b @ coef.T, 4.0)


@dataclass
class Surface:
    choices: dict
    scale: np.ndarray
    ok: np.ndarray
    mean_ref: np.ndarray
    sd_ref: np.ndarray
    ref: object
    cut: int
    orig: np.ndarray

    def stack(self):
        return np.stack([self.choices[k] for k in CALENDARS], axis=-1)


def originals(z, r, q, orig, cut):
    days = np.arange(int(orig[0]), int(orig[-1]) + 91)
    ok, _, _, mu, sd = apply(z[:cut], r, q, days, cut, 4, "orography")
    f = dict(
        mu=mu.astype("f4"),
        scale=sd.astype("f4"),
        orig=orig,
        cut=cut,
        refs=r.station.values[ok],
    )
    f.update(climatology(f, z[:cut], r, q))
    return f


def build(z, r, q, orig, cut, f=None):
    """Only pre-January histories may enter this function, even for a late issue."""
    assert len(z) == cut <= orig[0] and np.all(np.diff(orig) == 1)
    assert z.shape[1] == len(r) and set(r.station).isdisjoint(q.station)
    if f is None:
        f = originals(z, r, q, orig, cut)
    assert "labels" not in f and np.array_equal(f["orig"], orig)
    ok, bet, var = seasonals(z, cut, 4)
    ref = r[ok].reset_index(drop=True)
    assert np.array_equal(ref.station, f["refs"])
    days = np.arange(cut, orig[-1] + 91)
    t = np.arange(max(0, cut - round(12 * YEAR)), cut)
    mean = annual(t, 4) @ bet.T
    sd = np.sqrt(np.clip(annual(t, 2) @ var.T, 100.0, 6400.0))
    history = z[t][:, ok].astype(float)
    # Neighbor fill is confined to the pre-year reference records.
    a, seen = fill((history - mean) / sd, ref, 0)
    completed = mean + sd * a
    regular = smooth(completed, seen, t, days, bet, cut)
    equal = smooth(completed, seen, t, days, bet, cut, half=None)
    recent = smooth(completed, seen, t, days, bet, cut, half=3.0)
    trend = smooth(completed, seen, t, days, bet, cut, slope=True)
    plain = smooth(history, np.isfinite(history), t, days, bet, cut)
    original = weights(ref, q, "orography")
    fixed = geography(ref, q, False)
    varying = geography(ref, q, True)
    v = dict(
        unfilled=mapped(plain, ref, q, "orography", original),
        common=mapped(regular, ref, q, "orography", original),
        fixed_range=reduce_transfer(regular, ref, q, fixed),
        adaptive_range=reduce_transfer(regular, ref, q, varying),
        no_lapse=reduce_transfer(regular, ref, q, varying, False),
        equal_years=reduce_transfer(equal, ref, q, varying),
        recent_years=reduce_transfer(recent, ref, q, varying),
        trend=reduce_transfer(trend, ref, q, varying),
    )
    assert tuple(v) == ADDITIONAL
    choices = dict(season=f["season"], twelve=f["twelve"], harmonic=f["mu"])
    choices.update({k: x[orig[0] - cut :].astype("f4") for k, x in v.items()})
    assert all(
        a.shape == (len(orig) + 90, len(q))
        and np.isfinite(a).all()
        and np.min(a) >= 3.99
        for a in choices.values()
    )
    # The update observes only deviations from the regular reference cycle.
    sdref = np.sqrt(np.clip(annual(days, 2) @ var.T, 100.0, 6400.0))
    return Surface(choices, f["scale"], ok, regular, sdref, ref, cut, orig)
