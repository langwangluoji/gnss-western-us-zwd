"""Resampling at common issue dates and weather years for the transfer study."""

import itertools
import numpy as np

from transfer_setup import SEED
from resampling import REPS, draw_blocks, simultaneous


def blocks(year, n, span=90, reps=REPS):
    return draw_blocks(n, span, reps, np.random.default_rng(SEED + year * 1000 + span))


def balanced(n, reps, seed):
    """Year multiplicity is shared by every region. Duplicate years get distinct draws."""
    rng = np.random.default_rng(seed)
    table = rng.permutation(np.repeat(np.arange(n), reps)).reshape(reps, n)
    order = rng.random((n, reps)).argsort(1)
    return table, order


def combine(point, within, seed=SEED):
    """Input years x replicates x contrasts. Avoid enumerating n**n year samples."""
    n, reps = within.shape[:2]
    assert point.shape == (n, *within.shape[2:]) and n >= 2
    assert np.isfinite(within).all() and np.isfinite(point).all()
    table, order = balanced(n, reps, seed)
    counts = np.zeros((reps, n), float)
    outer = np.zeros((reps, *within.shape[2:]), float)
    for i in range(n):
        slot = np.nonzero(table == i)[0]
        assert len(slot) == reps
        counts[:, i] = np.bincount(slot, minlength=reps)
        np.add.at(outer, slot, within[i, order[i]] / n)
    assert (counts.sum(0) == reps).all() and (counts.sum(1) == n).all()
    years = np.tensordot(counts / n, point, axes=(1, 0))
    return dict(combined=outer, within=within.mean(axis=0), years=years)


def prefix(truth):
    gap = np.flatnonzero(~np.asarray(truth, dtype=bool))
    return int(gap[0]) if len(gap) else len(truth)


def intervals(annual, draws):
    center = annual.mean(0)
    assert draws.shape[1:] == center.shape and np.isfinite(draws).all()
    both, critical = simultaneous(center, draws)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    drop = (annual.sum(axis=0)[None] - annual) / (len(annual) - 1)
    return dict(
        gain=center,
        lower=low,
        upper=high,
        sim_low=both[0],
        sim_high=both[1],
        sd=draws.std(axis=0, ddof=1),
        critical=np.full_like(center, critical),
        median=np.median(annual, axis=0),
        positive=(annual > 1.0e-8).sum(0),
        omit_min=drop.min(0),
        omit_max=drop.max(0),
    )


def signflip(annual):
    """Two-sided self-normalized statistics and synchronized annual sign flips."""
    assert annual.ndim == 2 and len(annual) <= 15
    s = np.asarray(list(itertools.product([-1.0, 1.0], repeat=len(annual))))
    scale = np.sqrt((annual * annual).sum(0))
    z = (s @ annual) / np.maximum(1.0e-15, scale)
    observed = np.abs(z[-1])
    p = (np.abs(z) >= observed - 1.0e-12).mean(0)
    adjusted = (np.abs(z).max(1, keepdims=True) >= observed - 1.0e-12).mean(0)
    return p, adjusted
