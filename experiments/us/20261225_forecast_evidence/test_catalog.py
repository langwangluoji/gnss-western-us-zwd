"""Cross-panel audit checks independent of the annual ZWD archives."""

from pathlib import Path

import pandas as pd
import pytest

from attributions import station_links
from catalog import H, Z, digest, identifiers, load, read, stable
from sonde_distance import site_distances


def test_links():
    doc = """<h2>DOI link for this station: <a href="https://doi.org/10.7283/T01">https://doi.org/10.7283/T01</a></h2>
    <h2>DOI link for this station: <a href='http://dx.doi.org/10.7283/T02'>doi</a></h2>
    <a href="https://doi.org/10.1029/2018EO104623">Other source</a>"""
    assert station_links(doc) == ["10.7283/T01", "10.7283/T02"]


def test_sources_and_distances():
    z = identifiers()
    assert len(z) == 1769 and {"7ODM", "P401"} <= set(z)
    d = load(Z / "separation.json")
    assert d["panels"] == digest(Z / "separation.csv")
    p = read(Z / "separation.csv")
    assert p.nearest_planned_km.min() > 2
    assert p[p.kind != "balloon"].source_pool_within_2km.eq(0).all()
    assert p[p.kind != "balloon"].targets.sum() == 930
    assert p[p.kind == "balloon"].targets.sum() == 42
    assert (p.active_min <= p.active_max).all() and (p.active_max <= p.planned).all()
    assert p[p.study == "pacific"].remote_sites.eq(15).all()


def test_no_overwrites(tmp_path: Path):
    p = tmp_path / "new.dat"
    h = stable(p, b"field\n")
    assert stable(p, b"field\n") == h
    with pytest.raises(ValueError):
        stable(p, b"changed\n")
    assert digest(p) == h


def test_sounding_sensitivity():
    q = site_distances()
    assert not (q.registry5 & ~q.registry2).any()
    assert not (q.registry2 & ~q.preparation2).any()
    assert not (q.preparation2 & ~q.fit2).any()
    assert [
        q[k].sum() for k in ("full", "fit2", "preparation2", "registry2", "registry5")
    ] == [19, 16, 15, 13, 12]
    old = read(H / "evidence/windows_summary.csv").query("region=='balloon'")
    s = read(Z / "distance_summary.csv")
    both = s[s["sample"] == "full"].merge(
        old, on=["model", "endpoint"], validate="one_to_one"
    )
    assert len(both) == 84
    for k in ["rmse", "mae", "bias"]:
        assert (
            pd.to_numeric(both[k + "_x"]) - pd.to_numeric(both[k + "_y"])
        ).abs().max() < 6e-9
