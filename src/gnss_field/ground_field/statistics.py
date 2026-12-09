"""Synchronized calendar-block resampling for sparse 2019 development origins."""
import numpy as np


def calendar_block_weights(hours, replicates=2000, block_days=7, seed=42):
    start = int(np.datetime64('2019-01-01', 'h').astype('i8'))
    hours = np.asarray(hours)
    days = ((hours - start) // 24).astype(int)
    if np.any((hours < start) | (hours >= start + 365 * 24)):
        raise ValueError('Expected 2019 development origins')
    if replicates < 1 or not 1 <= block_days <= 365:
        raise ValueError('Invalid resampling dimensions')
    rng = np.random.default_rng(seed)
    starts = rng.integers(365, size=(replicates, int(np.ceil(365 / block_days))))
    sampled = ((starts[..., None] + np.arange(block_days)) % 365).reshape(replicates, -1)[:, :365]
    counts = np.zeros((replicates, 365), dtype=np.int32)
    np.add.at(counts, (np.arange(replicates)[:, None], sampled), 1)
    return counts[:, days]
