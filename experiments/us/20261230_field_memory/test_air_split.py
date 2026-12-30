"""Development-only split and paired support checks using synthetic and public data."""

import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("air_split", BASE / "air_split.py")
air = importlib.util.module_from_spec(spec)
spec.loader.exec_module(air)


def read(suffix):
    return pd.read_csv(
        BASE / "air" / f"splits{suffix}.csv",
        dtype={"site": str, "review_group": str, "group": str},
    )


def test_whitelist():
    for y in (2015, 2019, 2020):
        with pytest.raises(ValueError):
            air.calendar_axes(y)
        with pytest.raises(ValueError):
            air.load_masks("temperature", y, None)


@pytest.mark.parametrize("year", [2016, 2017, 2018])
def test_time_bounds(year):
    h, ix, season, day = air.calendar_axes(year)
    assert h[ix[0] - 336] == np.datetime64(f"{year}-01-01T01")
    assert h[ix[-1] + 6] == np.datetime64(f"{year}-12-31T23")
    assert np.all(np.diff(ix) == 1)
    assert set(season) == set(range(4))
    assert day[0] == 14


def test_colocation_across_grid_edges():
    frame = pd.DataFrame(
        {
            "domain": "ozone",
            "site": ["a", "b", "c", "d"],
            "review_group": ["a", "a", "c", "d"],
            "lat": [34.9999, 35.0001, 35.5, 34.5],
            "lon": -115.5,
        }
    )
    groups = air.assign(frame)
    assert groups.grid.nunique() == 2
    assert groups.block.nunique() == groups.role.nunique() == 1


def test_no_mask_based_split_or_dev_roster_backfill():
    meta = pd.read_csv(
        BASE / "air/coverage.csv", dtype={"site": str, "review_group": str}
    )
    published = read("")
    for domain, frame in meta.groupby("domain"):
        expected = published[published.domain == domain].reset_index(drop=True)
        changed = frame.sample(frac=1, random_state=133).copy()
        changed.loc[changed.year == 2018, "valid_hours"] = 0
        actual = air.reference_roster(air.assign(changed), changed)
        pd.testing.assert_frame_equal(actual, expected)
        assert expected.groupby("review_group").role.nunique().max() == 1
        assert expected.groupby("block").role.nunique().max() == 1
        refs = expected[expected.reference]
        assert refs.role.eq("train").all() and not refs.review_group.duplicated().any()


def test_feasible_pairs_and_horizon():
    m = np.ones((343, 3), dtype=bool)
    labels = np.ones(len(m), dtype=bool)
    issue = np.array([336])
    full = air.support(m, labels, issue)
    assert full["fixed_triplet"][0] and full["rectangle"][0] and full["six_drop"][0]
    assert not full["natural_gap"][0]
    m[336, 2] = False
    labels[-1] = False
    reduced = air.support(m, labels, issue)
    assert reduced["paired"][0] and reduced["natural_gap"][0]
    assert not reduced["fixed_triplet"][0] and not reduced["paired_through_h6"][0]
    m[335:337, 1:] = False
    assert not air.support(m, labels, issue)["paired"][0]
    m[:335] = False
    m[335:337] = True
    assert not air.support(m, labels, issue)["paired"][0]
    with pytest.raises(ValueError):
        air.support(m, labels, np.array([335]))


def test_references_and_totals():
    assignments = read("")
    rows = read("_support")
    summary = read("_summary")
    blocks = read("_blocks")
    assert set(rows.year) == set(air.YEARS) and len(summary) == 6
    for r in summary.itertuples():
        domain = assignments[assignments.domain == r.domain]
        refs = domain[domain.reference].set_index("site").review_group.to_dict()
        assert len(refs) == r.reference_pool
        targets = rows[(rows.domain == r.domain) & (rows.year == r.year)]
        assert len(targets) == r.target_groups and targets.role.eq(r.role).all()
        for q in targets.itertuples():
            selected = [refs[site] for site in q.reference_sites.split("|")]
            assert len(set(selected)) == len(selected) == 16 and q.group not in selected
        ok = targets[targets.eligible]
        assert ok.paired.sum() == r.paired_eligible
        assert ok.fixed_triplet.sum() == r.fixed_triplet_eligible
        assert targets.fixed_triplet.le(targets.paired).all()
        fixed = targets[targets.fixed_eligible]
        assert fixed.fixed_seasons.eq(4).all() and fixed.fixed_triplet.ge(120).all()
        assert fixed.fixed_triplet.sum() == r.fixed_screen_hours
        assert fixed.block.nunique() == r.fixed_screen_blocks
        assert len(fixed) == r.fixed_screen_groups
        assert ok[["DJF", "MAM", "JJA", "SON"]].min().min() > 0
        for width in (7, 14, 28):
            a = blocks[
                (blocks.domain == r.domain)
                & (blocks.year == r.year)
                & (blocks.days == width)
            ]
            assert a.paired.sum() == r.paired_eligible
            assert a.fixed.sum() == r.fixed_screen_hours
            assert a.fixed.gt(0).sum() == getattr(r, f"fixed_cells_{width}")
            assert a.space.nunique() == r.eligible_blocks
            assert a.time_id.nunique() == getattr(r, f"time_blocks_{width}")
            assert len(a) == getattr(r, f"occupied_cells_{width}")
