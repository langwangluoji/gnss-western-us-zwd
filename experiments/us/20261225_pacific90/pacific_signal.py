"""Pre-January reference fits and trailing, incomplete-history-aware predictors."""

from dataclasses import dataclass
import numpy as np

from pacific_frame import PACIFIC, timeidx
from background import seasonals
from reference_update import weights
from compare import windows
from season import annual

BANDS = ((8, 14), (15, 30), (31, 60), (61, 90))
LOOK = 90


@dataclass
class Segment:
    orig: np.ndarray
    local: np.ndarray
    remote: np.ndarray
    donor: np.ndarray
    outcome: np.ndarray | None
    ref_count: int
    remote_count: int


def running(x, k, rows):
    """k-day sum, divided by #available days with a half-window floor."""
    assert np.min(rows) >= k - 1 and np.max(rows) < len(x)

    def total(u):
        z = np.cumsum(np.vstack([np.zeros((1, u.shape[1])), u]), axis=0, dtype=float)
        return z[rows + 1] - z[rows - k + 1]

    return total(np.nan_to_num(x)) / np.maximum(0.5 * k, total(np.isfinite(x)))


def aggregate(x, w):
    seen = np.isfinite(x)
    u = np.nan_to_num(x)
    mass = seen.astype(float) @ w.T
    count = seen.sum(1, keepdims=True)
    center = np.divide(
        u.sum(1, keepdims=True),
        count,
        out=np.full((len(x), 1), np.nan),
        where=count > 0,
    )
    near = np.divide(
        u @ w.T,
        mass,
        out=np.broadcast_to(center, mass.shape).copy(),
        where=mass >= 0.05,
    )
    return center, near


def regional(x, w, rows):
    a, b = aggregate(np.clip(x, -4, 4), w)
    broad = np.stack([running(a, k, rows) for k in [5, 30, 90]], axis=-1)
    local = np.stack([running(b, k, rows) for k in [5, 30, 90]], axis=-1)
    return np.concatenate([np.broadcast_to(broad, local.shape), local - broad], axis=-1)


def responses(x, w):
    """Average observed historical regional reference departures over actual dates."""
    _, v = aggregate(x, w)
    series = windows(v)
    out = []
    for a, b in BANDS:
        z = series[..., a - 1 : b]
        n = np.isfinite(z).sum(-1)
        out.append(
            np.where(
                n >= 0.8 * (b - a + 1), np.nansum(z, axis=-1) / np.maximum(1, n), np.nan
            )
        )
    return np.stack(out, axis=-1)


def standard(pre, degree=4):
    ok, b, v = seasonals(pre, len(pre), degree)

    def transform(days, x):
        assert len(x) == len(days)
        return (x[:, ok] - annual(days, degree) @ b.T) / np.sqrt(
            np.clip(annual(days, 2) @ v.T, 100.0, 6400.0)
        )

    return ok, transform


def boxes(x, groups, rows):
    cols = []
    for key in PACIFIC:
        a = x[:, groups == key]
        n = np.isfinite(a).sum(1)
        cols.append(np.where(n > 0, np.nansum(a, axis=1) / np.maximum(n, 1), np.nan))
    u = np.column_stack(cols)
    s = running(u, 60, rows)
    return np.c_[s, running(u, 15, rows) - s]


def block(z, r, q, m, station, year, orig, training):
    """z contains local records through the last possible label in training.
    At issuance the inputs are physically truncated at the last requested day.
    """
    cut = timeidx(f"{year}-01-01")
    assert len(z) == len(m) and cut <= orig[0] and np.all(np.diff(orig) == 1)
    assert orig[-1] < timeidx(f"{year + 1}-01-01")
    assert len(z) == int(orig[-1]) + 1 + 90 * int(training)
    assert z.shape[1] == len(r) and m.shape[1] == len(station)
    assert set(q.station).isdisjoint(r.station) and set(station.station).isdisjoint(
        q.station
    )
    good, s = standard(z[:cut])
    if good.sum() < 10:
        if training:
            return None
        raise ValueError("Insufficient pre-year reference history.")
    avail, h = standard(m[:cut])
    wt = weights(r[good].reset_index(drop=True), q)
    end = int(orig[-1]) + 1
    start = int(orig[0]) - LOOK + 1
    days = np.arange(start, end)
    assert start >= 365
    rows = orig - start
    x = regional(s(days, z[start:end]), wt, rows)
    names = station.box.to_numpy()[avail]

    def v(delay):
        return boxes(
            np.clip(h(days, m[start - delay : end - delay]), -4, 4), names, rows
        )

    u = v(0)
    d = v(365)
    y = None
    if training:
        dt = np.arange(int(orig[0]), end + 90)
        y = responses(s(dt, z[orig[0] : end + 90]), wt)
    assert x.shape == (len(orig), len(q), 6) and u.shape == d.shape == (
        len(orig),
        2 * len(PACIFIC),
    )
    assert all(np.isfinite(k).all() for k in (x, u, d))
    return Segment(orig, x, u, d, y, int(good.sum()), int(avail.sum()))


def samples(z, r, q, m, station, startyear, year):
    """Hold January fixed. All past labels are complete by the preceding 31 December."""
    bound = timeidx(f"{year}-01-01")
    assert len(z) == len(m) == bound
    data = []
    for t in range(startyear, year):
        days = np.arange(
            timeidx(f"{t}-01-01"), min(timeidx(f"{t + 1}-01-01"), bound - 90)
        )
        if not len(days):
            continue
        end = days[-1] + 91
        part = block(z[:end], r, q, m[:end], station, t, days, True)
        if part is not None:
            data.append((t, part))
    if data:
        assert data[-1][1].orig[-1] + 90 == bound - 1
    return data
