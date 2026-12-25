"""Geometry and calendar for a separate South American spatial transfer study."""

from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd

SA = Path(__file__).resolve().parent
Z = SA.parent / "20261225_field_learning"
K = Z / "regional"
sys.path[:0] = [str(Z), str(K)]
from domain import (
    ROOT,
    GF,
    STORE,
    US,
    H,
    GEO,
    read,
    utc,
    dump,
    table,
    digest,
    immutable,
)

HOME = STORE / "south_america"
PUBLIC = SA / "evidence"
BOXES = {"andes": (-44, -20, -76, -64), "east_sa": (-33, -11, -60, -38)}
SECTORS = tuple(BOXES)
SEEDS = (17, 42)
ROLES = ("reference", "query")
START = utc("2024-01-01")
FIRST = utc("2025-01-01")
STOP = utc("2026-11-02")
SEAL = SA / "sealed.json"
RECEIPT = HOME / "opened.json"


def freeze(file, **arrays):
    out = io.BytesIO()
    np.savez(out, **arrays)
    immutable(file, out.getvalue())
    return digest(file)


def require_open():
    if SEAL.exists() or RECEIPT.exists() or (HOME / "query_records").exists():
        raise RuntimeError("Predictions already sealed or released")


def names(reg, role):
    assert reg in SECTORS and role in ROLES
    path = SA / "locations.csv"
    assert read(SA / "catalogue.json")["selected"] == digest(path)
    source = pd.read_csv(path, dtype={"station": str}, float_precision="round_trip")
    assert source.station.is_unique and len(source) == 144
    rows = source[(source.region == reg) & (source.role == role)].reset_index(drop=True)
    assert len(rows) == (48 if role == "reference" else 24)
    return rows


def sites(reg, role):
    path = SA / "geometry.csv"
    record = read(SA / "terrain_record.json")
    assert digest(path) == record["features"]
    data = pd.read_csv(path, dtype={"station": str}, float_precision="round_trip")
    subset = data[(data.region == reg) & (data.role == role)].reset_index(drop=True)
    np.testing.assert_array_equal(names(reg, role).station, subset.station)
    assert np.isfinite(subset[GEO]).all().all()
    return subset


def issues(calibration):
    if calibration:
        days = np.arange(START, FIRST, 24)
        ts = days + np.arange(len(days)) % 24
        return ts[(ts >= START + 336) & (ts + 6 < FIRST)]
    days = np.arange(FIRST, utc("2026-11-01"), 24)
    ts = (
        days[:, None] + (np.arange(len(days)) % 6)[:, None] + np.arange(0, 24, 6)
    ).ravel()
    from domain import schedule

    np.testing.assert_array_equal(ts, schedule())
    assert ts.max() + 6 < STOP and len(ts) == 2676
    return ts
