"""Checks for the second panel, independent of observations."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from transfer_setup import BASE, FIRST, LAYOUTS, REGIONS, fixed, schedule, stations


def test_no_station_reuse():
    t = fixed()
    assert t.station.is_unique
    assert set(t.station).isdisjoint(stations("test").station)
    assert set(t.station).isdisjoint(stations("dev").station)
    assert set(t.station).isdisjoint(stations("train").station)
    assert set(t.station).isdisjoint(pd.read_csv(BASE / "spatial_sites.csv").station)
    assert len(fixed(role="target")) == 224
    for region in REGIONS:
        q = fixed(region, "target")
        r = (stations("train").iloc[LAYOUTS[FIRST]] if region == "west"
             else fixed(region, "reference"))
        d = cdist(q[["x", "y"]], r[["x", "y"]]) / 1000
        np.testing.assert_allclose(d.min(1), q.nearest_km, atol=1.e-5)
        assert d.min() > 5
        assert (q.Dtbeg < "2017-01-01").all()
        assert (q.Dtend > "2025-12-01").all()


def test_acquisition_schedule():
    ref, tgt = list(schedule("reference")), list(schedule("target"))
    assert len(ref) == len(set(ref)) == 4048
    assert len(tgt) == len(set(tgt)) == 2016
    assert {year for _, _, year in tgt} == set(range(2017, 2026))
    assert {s for _, s, _ in tgt}.isdisjoint(s for _, s, _ in ref)
