"""Offline tests run against synthetic records and the small published audit tables."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("coast_audit", Path(__file__).with_name("coast_audit.py"))
coast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coast)


def read(name):
    with (coast.PUBLIC / (name+".csv")).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def payload(records):
    return json.dumps({"metadata": {"id": "8571421"}, "data": [
        {"t": time, "f": flags, "v": value} for time, flags, value in records]})


def test_catalogue_only_future():
    raw = b'<DataInventory id="8571421"><parameter first="2017-11-11 12:00" last="2021-12-31 23:00" name="Verified Hourly Height Water Level"/></DataInventory>'
    spans = coast.inventory_spans(raw, "8571421")
    assert coast.overlaps(spans, 2019) and not coast.overlaps(spans, 2016)
    with pytest.raises(ValueError):
        coast.labels_url("8571421", 2019)
    with pytest.raises(ValueError):
        coast.height(b"", "8571421", 2019)


def test_datum_must_have_numeric_tie():
    obj = {"units": "meters", "OrthometricDatum": "NAVD88", "datums": []}
    assert not coast.navd(obj)
    obj["datums"].append({"name": "NAVD88", "value": 0.0})
    assert coast.navd(obj)
    obj["superseded"] = "2020"
    assert not coast.navd(obj)


def test_qc_retains_negative_and_zero():
    raw = payload([("2016-01-01 00:00", "0,0", "-0.3"), ("2016-01-01 01:00", "1,0", "2"),
                   ("2016-01-01 02:00", "0,1", "1"), ("2016-01-01 03:00", "1,1", ""),
                   ("2016-12-31 23:00", "0,0", "0")])
    x, n = coast.height(raw, "8571421", 2016)
    assert len(x) == 8784 and np.isclose(x[0], -.3) and x[-1] == 0
    assert n["usable"] == 2 and n["gap_h"] == 8782
    assert n["empty"] == n["inferred"] == n["limit_only"] == 1
    assert coast.max_gap([True, False, False]) == 2
    assert coast.max_gap([False, False, False]) == 3


@pytest.mark.parametrize("t", ["2018-01-01 00:00", "2018-02-17 12:06", "2019-01-01 00:00"])
def test_duplicates_clock_and_bounds(t):
    raw = payload([("2018-01-01 00:00", "0,0", "0"), (t, "0,0", "0.4")])
    with pytest.raises(ValueError):
        coast.height(raw, "8571421", 2018)


def test_public_tables():
    catalogue, coverage, quality = map(read, ("catalogue", "coverage", "quality"))
    connected = {r["site"] for r in catalogue if int(r["connected"])}
    physical = {r["site"] for r in catalogue if int(r["datum_ok"])}
    assert len(catalogue) == 16 and len(physical) == 14 and len(connected) == 12
    assert connected < physical and len(quality) == 42 and len(coverage) == 6
    for row in coverage:
        subset = connected if row["network"] == "connected" else physical
        group = [r for r in quality if r["year"] == row["year"] and r["site"] in subset]
        assert {r["site"] for r in group} == subset
        assert sum(int(r["usable"]) for r in group) == int(row["valid"])
        for r in group:
            assert sum(int(r[k]) for k in ("absent", "empty", "inferred", "limit_only", "usable")) == int(row["hours"])
    pairs = read("pairs")
    assert len({(r["site1"],r["site2"]) for r in pairs if r["site1"] in connected and r["site2"] in connected}) == 66
    assert sum(int(r["barrier"]) for r in pairs) == 65
    source = {r["url"] for r in read("sources") if r["file"].startswith("height/")}
    assert source == {coast.labels_url(i, yr) for i in physical for yr in coast.YEARS}
