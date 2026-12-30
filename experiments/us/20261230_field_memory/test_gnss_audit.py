"""Check grouping, training cutoffs and public score arithmetic without private data."""
import json

import numpy as np
import pytest

from gnss_audit import DEV0, H0, HERE, allowed_groups, check_schedule, site_macro


def test_whitelist_and_roles():
    approved = {"A": ("development", "2019")}
    assert allowed_groups(approved, ["unknown,ignored", "A,5,development,2019"]) == {"A": 5}
    for rows in [[], ["A,1,development,2018"], ["A,1,development,2019"] * 2]:
        with pytest.raises(ValueError):
            allowed_groups(approved, rows)


def test_same_group_hour_does_not_count_twice():
    e = np.array([[3, 4, -2, np.nan], [np.nan, 2, 2, np.nan]])
    r = site_macro(e, [0, 0, 1, 2])
    assert (r["sites"], r["pairs"], r["co_observed"]) == (2, 4, 1)
    assert np.isclose(r["rmse_mm"], (np.sqrt((12.5+4)/2)+2)/2)
    assert not np.isclose(site_macro(e, np.arange(4))["rmse_mm"], r["rmse_mm"])
    with pytest.raises(ValueError):
        site_macro(np.full((1, 1), np.nan), [0])


def test_schedule_forbids_sibling_codes_and_future_training_labels():
    g = np.array([5, 5, 7, 9])
    ctx = np.array([[True, False, False, False]])
    fit = np.array([0, 1, 2])

    def check(code, when):
        return check_schedule(ctx, np.array([[code]]), np.array([when]), g, fit)

    assert check(2, H0+167) == 1
    assert check(2, DEV0-7) == 0
    for i in (0, 1, 3):
        with pytest.raises(ValueError):
            check(i, H0+336)
    with pytest.raises(ValueError, match="endpoints"):
        check(2, DEV0-6)


def test_public_aggregation():
    r = json.loads((HERE / "gnss/summary.json").read_bytes())
    rows = r["scores"]
    assert len({(s["seed"], s["layout"]) for s in rows}) == len(rows) == 6
    assert all(s["group_hours"] + s["concurrent_codes_group_hours"] ==
               r["coverage"]["valid_by_lead"][0] for s in rows)
    for key, val in r["mean"].items():
        np.testing.assert_allclose(np.mean([s[key] for s in rows]), val, rtol=1e-12)
    assert np.isclose(r["mean"]["code_mm"], 9.35685416274)
