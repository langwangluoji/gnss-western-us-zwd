"""Paired field resampling and factorial contrasts. All inputs supplied by callers."""

from itertools import combinations, product

import numpy as np
import pandas as pd

DRAWS = 4096
BOOT = 25122026
FACTORS = "GQH"
FACTORIAL = ("111", "110", "101", "011", "100", "010", "001", "000")
PRIMARY = ("111-kriging", "111-wave", "111-attention", "G", "Q", "H")
ENDPOINTS = ["now"] + [f"h{i}" for i in range(1, 7)] + ["future"]


def units(a):
    labels, ix = np.unique(np.asarray(a), axis=0, return_inverse=True)
    return labels, ix.ravel()


def multiplicities(n, draws, rng):
    if n <= 0:
        raise ValueError("No groups")
    result = np.ones((draws + 1, n), dtype=np.float64)
    result[1:] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return result


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def endpoints(values):
    if values.shape[-1] != 7:
        raise ValueError("Seven leads are required")
    return np.concatenate([values, values[..., 1:].mean(-1, keepdims=True)], axis=-1)


def time_sum(arr, blocks):
    # Each event is assigned once. No approximation of a station RMSE by
    # the mean of per-date RMSEs.
    if not np.all(blocks[1:] >= blocks[:-1]):
        raise ValueError("Sort origins before resampling")
    starts = np.r_[0, np.flatnonzero(blocks[1:] != blocks[:-1]) + 1]
    return np.add.reduceat(arr, starts, axis=0, dtype=np.float64)


class Blocks:
    """The observed statistic is row zero of every result."""

    def __init__(self, ts, q, days=14, km=200, draws=DRAWS, seed=BOOT, anchor=None):
        time = np.asarray(ts, dtype=np.int64)
        if not np.all(time[1:] >= time[:-1]):
            raise ValueError("Unordered times")
        self.days = days
        self.km = km
        self.draws = draws
        self.seed = seed
        self.rt = np.random.default_rng(seed)
        self.rx = np.random.default_rng(seed + 1)
        base = time.min() if anchor is None else int(anchor)
        self.time, self.t = units((time // 24 - base // 24) // days)
        self.space, self.s = units(self.geo(q))
        self.B = multiplicities(len(self.time), draws, self.rt)
        self.A = multiplicities(len(self.space), draws, self.rx)
        self.station = self.A[:, self.s]

    def geo(self, q):
        """q is stored in units of a thousand km horizontally."""
        return np.floor(np.asarray(q, dtype=np.float64)[:, :2] * 1000 / self.km).astype(
            np.int64
        )

    def records(self):
        return dict(
            days=self.days,
            km=self.km,
            draws=self.draws,
            seed=self.seed,
            time_groups=len(self.time),
            space_groups=len(self.space),
            stations_per_square=np.bincount(self.s).tolist(),
            issues_per_time_block=np.bincount(self.t).tolist(),
        )

    def series(self, sums, counts):
        """Ratio of sums over time for scores defined on complete panels."""
        return ratio(self.B @ time_sum(sums, self.t), self.B @ time_sum(counts, self.t))

    def pair_weights(self, q, i, j, method):
        """Return draw-by-group multiplicities and the pair-to-group map."""
        if method == "midpoint":
            grid = self.geo((q[i].astype(float) + q[j].astype(float)) / 2)
            unique, group = units(grid)
            boot = multiplicities(
                len(unique), self.draws, np.random.default_rng(self.seed + 2)
            )
        elif method == "endpoints":
            pairs = np.sort(np.stack([self.s[i], self.s[j]], axis=1), axis=1)
            xy, group = units(pairs)
            boot = self.A[:, xy[:, 0]] * np.where(
                xy[:, 0] == xy[:, 1], 1, self.A[:, xy[:, 1]]
            )
        else:
            raise ValueError(method)
        return boot, group


class Macro:
    """Exact station macro RMSE under fixed eligibility and a shared valid mask."""

    def __init__(self, blocks, observed, minimum, required=None):
        self.blocks = blocks
        self.observed = np.asarray(observed, dtype=bool)
        self.minimum = minimum
        if self.observed.shape[:2] != (len(blocks.t), len(blocks.s)):
            raise ValueError("Incompatible sizes")
        self.eligible = self.observed.sum(0) >= minimum
        if required is not None:
            self.eligible &= required
        count = time_sum(self.observed, blocks.t)
        self.count = self.expand(count)
        self.keep = (self.count > 0) & self.eligible[None]

    def expand(self, per_block):
        n = self.blocks.draws + 1
        return (self.blocks.B @ per_block.reshape(len(self.blocks.time), -1)).reshape(
            n, *per_block.shape[1:]
        )

    def evaluate(self, error, regions=None):
        """Return [draw, mode, region, lead]. mode 0 is two-way. mode 1 is temporal."""
        if not np.array_equal(np.isfinite(error), self.observed):
            raise ValueError("Inconsistent eligibility masks")
        parts = time_sum(
            np.square(np.where(self.observed, error, 0.0), dtype=np.float64),
            self.blocks.t,
        )
        station = np.sqrt(ratio(self.expand(parts), self.count))
        out = self.reduce(np.where(self.keep, station, 0), regions)
        return endpoints(out)

    def reduce(self, values, regions):
        if regions is None:
            regions = [np.ones(values.shape[1], dtype=bool)]
        rows = []
        for region in regions:
            filtered = self.keep & np.asarray(region, dtype=bool)[None, :, None]
            mult = self.blocks.station[..., None]
            pooled = values * filtered
            two = ratio((pooled * mult).sum(1), (filtered * mult).sum(1))
            time = ratio(pooled.sum(1), filtered.sum(1))
            rows.append(np.stack([two, time], axis=1))
        return np.stack(rows, axis=2)


def factorial():
    lookup = {}
    for n in range(1, 4):
        for ix in combinations(range(3), n):
            key = "".join(FACTORS[k] for k in ix)
            lookup[key] = {
                z: float(np.prod([2 * int(z[k]) - 1 for k in ix]) / (2 ** (3 - n)))
                for z in FACTORIAL
            }
    return lookup


def simple_effects():
    pairs = []
    for k in range(3):
        for bits in product("01", repeat=2):
            z = "".join(bits)
            pairs.append((z[:k] + "1" + z[k:], z[:k] + "0" + z[k:]))
    return pairs


def differences(results, pairs=None, include_factorial=True):
    contrasts = {}
    for a, b in pairs or []:
        if a in results and b in results:
            contrasts[f"{a}-{b}"] = results[a] - results[b]
    if include_factorial and set(FACTORIAL) <= set(results):
        for k, weights in factorial().items():
            contrasts[k] = sum(v * results[x] for x, v in weights.items())
    return contrasts


def stats(x, simultaneous=None):
    """x is observed + bootstrap rows by contrasts. Pairwise finite draws only."""
    if isinstance(x, dict):
        x = pd.DataFrame(x)
    if not isinstance(x, pd.DataFrame):
        raise TypeError("Pass named contrasts")
    values = x.to_numpy(dtype=float)
    observed = values[0]
    draws = values[1:]
    n = np.isfinite(draws).sum(0)
    if not np.isfinite(observed).all() or np.any(n < 0.90 * len(draws)):
        raise ValueError("Insufficient paired support")
    lo, hi = np.nanquantile(draws, [0.025, 0.975], axis=0)
    se = np.nanstd(draws, axis=0, ddof=1)
    frame = pd.DataFrame(
        dict(name=x.columns, estimate=observed, se=se, lo=lo, hi=hi, valid_draws=n)
    )
    if simultaneous:
        positions = x.columns.get_indexer(simultaneous)
        if min(positions) < 0:
            raise ValueError("Missing primary contrast")
        s = se[positions]
        use = np.isfinite(draws[:, positions]).all(1)
        if not np.all(s > 0) or use.sum() < 0.9 * len(draws):
            raise ValueError("Degenerate primary family")
        largest = np.max(
            np.abs((draws[use][:, positions] - observed[positions]) / s), axis=1
        )
        cutoff = np.quantile(largest, 0.95)
        frame.loc[positions, "critical"] = cutoff
        frame.loc[positions, "sim_lo"] = observed[positions] - cutoff * s
        frame.loc[positions, "sim_hi"] = observed[positions] + cutoff * s
    return frame
