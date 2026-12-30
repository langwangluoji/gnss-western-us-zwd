"""Boundary, identity and inventory tests. No network or local archives required."""

import importlib.util
import io
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("air_audit", HERE / "air_audit.py")
air = importlib.util.module_from_spec(spec)
spec.loader.exec_module(air)


@pytest.mark.parametrize("fn", [air.bounds, air.source_files])
def test_no_2019_product(fn):
    with pytest.raises(ValueError):
        fn(2019)


def test_gmt_start_boundary():
    h = ",".join(["x"] * 11 + ["Date GMT", "Time GMT", "Sample Measurement"])
    rows = [h] + [
        ('"06",' + "," * 10 + f'"{when}","{clock}",' + value)
        for when, clock, value in [
            ("2018-12-31", "22:00", "valid"),
            ("2018-12-31", "23:00", "boundary"),
            ("2019-01-01", "00:00", "heldout"),
        ]
    ]
    dropped = Counter()
    [buf] = air.epa_batches(
        io.BytesIO(("\n".join(rows) + "\n").encode()), 2018, dropped
    )
    assert buf.getvalue().splitlines() == [line.encode() for line in rows[:2]]
    assert sum(dropped.values()) == 2


def test_location_components():
    rows = [
        {"site": s, "position_set": p}
        for s, p in [
            ("a", "40,-110"),
            ("b", "40.001,-110"),
            ("b", "44,-109"),
            ("c", "44,-109"),
            ("d", "46,-108"),
        ]
    ]
    stats = air.location_screen(rows)
    assert stats["location_components"] == 2 and stats["multiple_positions"] == ["b"]
    assert [r["review_group"] for r in rows] == ["a", "a", "a", "a", "d"]


def test_public_receipts():
    d = json.loads((HERE / "air/audit.json").read_bytes())
    c = pd.read_csv(HERE / "air/coverage.csv", dtype={"site": str})
    files = pd.read_csv(HERE / "air/sources.csv")
    assert len(files) == 135 and set(files.file[files.file.str.contains("2019")]) == {
        "index_2019.html"
    }
    assert files.sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert len(d["stats"]) == 6
    for r in d["stats"]:
        sub = c[(c.year == r["year"]) & (c.domain == r["domain"])]
        assert len(sub) == r["distinct_sites"]
        assert sub.valid_hours.sum() == r["site_hours"]
        assert sub.denominator.sum() == r["possible"]
        assert sub.denominator.eq(air.bounds(r["year"])).all()
        assert sum(r["excluded_source_timestamps"].values()) == r["excluded_endpoints"]
        assert sub.complete_337.sum() == r["complete_337"]
