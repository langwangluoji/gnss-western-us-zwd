"""Private western release I/O and immutable public outputs. Run with python -B."""

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
F = OUT.parents[1] / "20261225_field_learning"
sys.path.insert(0, str(F))
from domain import HERE, STORE, digest, read, table  # noqa: E402

assert HERE == F
SEEDS = (17, 42)


def released(raw):
    path = STORE / "verification/hourly_pairs.npz"
    info = read(F / "evidence/release.json")
    assert digest(path) == info["data"]
    with np.load(path) as f:
        y = f["y"].astype(float)
        for key in ("ts", "names"):
            np.testing.assert_array_equal(f[key], raw[key])
    assert list(y.shape) == info["shape"]
    np.testing.assert_array_equal(
        (np.isfinite(y).sum(0) >= 120).sum(0), info["sites_by_lead"]
    )
    return y


def write(name, df):
    table(OUT / (name + ".csv"), df)
