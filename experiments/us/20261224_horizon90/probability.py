"""Prediction laws on complete future windows. See probability_plan.json."""

import numpy as np
from compare import windows
from daily import OUT
from scipy.special import ndtr, ndtri
from spec import BANDS

LAW = OUT / "distribution"
GRID = np.arange(1, 200) / 200.0
LEVELS = np.array([50, 80, 90, 95])
NAMES = {f"D{i}": (i, i) for i in range(1, 91)} | BANDS
INV_SQRT_PI = 1 / np.sqrt(np.pi)


def label(a, b):
    return f"D{a}" if a == b else f"D{a}-{b}"


def scale(standard, a, b):
    return windows(standard)[..., a - 1 : b].mean(-1, dtype="f8")


def read(name):
    with np.load(LAW / (name + ".npz")) as f:
        assert f["labels"].tolist() == list(NAMES)
        return {k: f[k] for k in ("q", "rms", "path", "n")}


def intervals(law, k, mu, s, level, kind="empirical"):
    idx = list(NAMES).index(k)
    if kind == "empirical":
        low, high = law["q"][idx, [100 - level - 1, 100 + level - 1]]
    elif kind == "gaussian":
        high = ndtri((1 + level / 100.0) / 2) * law["rms"][idx]
        low = -high
    elif kind == "path":
        high = law["path"][list(LEVELS).index(level)] * law["rms"][idx]
        low = -high
    else:
        raise ValueError(kind)
    return np.maximum(0, mu + s * low), np.maximum(0, mu + s * high)


def rectified_gaussian(mu, sd, y):
    """CRPS of max(0,N(mu,sd^2)), integrating out the part of the CDF below zero."""
    x = (y - mu) / sd
    a = -mu / sd
    inner = ndtr(a)

    def phi(z):
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    left = a * inner**2 + 2 * inner * phi(a) - ndtr(a * np.sqrt(2)) * INV_SQRT_PI
    return sd * (x * (2 * ndtr(x) - 1) + 2 * phi(x) - INV_SQRT_PI - left)


def empirical_crps(mu, s, y, grid):
    """Exactly E|X-y|-0.5 E|X-X'| for a uniformly weighted, rectified empirical law."""
    mu = np.asarray(mu, dtype="f8")
    s = np.asarray(s, dtype="f8")
    y = np.asarray(y, dtype="f8")
    q = np.asarray(grid, dtype="f8")
    n = len(q)
    assert (np.diff(q) >= 0).all() and (s > 0).all()
    stop = np.searchsorted(q, -mu / s, side="right")
    loc = np.searchsorted(q, (y - mu) / s, side="right")
    Q = np.r_[0, np.cumsum(q)]
    w = 2 * np.arange(1, n + 1) - n - 1
    V = np.r_[0, np.cumsum(w * q)]
    W = np.r_[0, np.cumsum(w)]
    total = (n - stop) * mu + s * (Q[-1] - Q[stop])
    left = (loc - stop) * mu + s * (Q[loc] - Q[stop])
    first = ((2 * loc - n) * y + total - 2 * left) / n
    second = (s * (V[-1] - V[stop]) + mu * (W[-1] - W[stop])) / (n * n)
    return first - second


def independent_sd(law, standard, a, b):
    x = windows(standard)[..., a - 1 : b] * law["rms"][a - 1 : b]
    return np.sqrt(np.sum(x * x, axis=-1)) / (b - a + 1)


def values(law, k, mu, s, y, mode, ind_sd=None):
    """Elementwise verification statistics. Caller fixes the support."""
    idx = list(NAMES).index(k)
    if mode == "empirical":
        crps = empirical_crps(mu, s, y, law["q"][idx])
    else:
        if mode == "independent":
            assert ind_sd is not None
            sd = ind_sd
        elif mode == "gaussian":
            sd = law["rms"][idx] * s
        else:
            raise ValueError(mode)
        crps = rectified_gaussian(mu, sd, y)
    stats = {"crps": crps}
    for level in LEVELS:
        if mode == "empirical":
            low, high = intervals(law, k, mu, s, level)
        else:
            half = ndtri(0.5 + level / 200.0) * sd
            low, high = np.maximum(0, mu - half), np.maximum(0, mu + half)
        stats[f"cover{level}"] = ((y >= low) & (y <= high)).astype(float)
        stats[f"width{level}"] = high - low
        stats[f"is{level}"] = (high - low) + 2 / (1 - level / 100.0) * (
            np.maximum(0, low - y) + np.maximum(0, y - high)
        )
    return stats
