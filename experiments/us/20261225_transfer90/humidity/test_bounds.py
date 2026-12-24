"""Exhaustive independent check of simultaneous lower and upper scenario choices."""

import itertools
import numpy as np
from bounds import limits


def test_shared_valid_date_extrema():
    # Two partially overlapping five-day windows with opposing forecast changes.
    b = np.full((2, 1, 90), 80.0)
    m = b.copy()
    m[0] += 0.8
    m[1] -= 1.5
    d = np.full((3, 92, 1), np.nan)
    d[:, 1:7, 0] = np.arange(72.0, 78.0) + np.array([[0.0], [0.6], [2.0]])
    d[:, 3, 0] = np.nan
    z = limits(b, m, d, 1, 5, 1, 1)
    assert z["records"] == 2 and z["sites"] == 1
    val = []
    for seq in itertools.product([0.0, 2.0], repeat=6):
        y = np.arange(72.0, 78.0) + np.array(seq)
        y[2] = np.nan
        a = np.array([np.nanmean(y[:5]), np.nanmean(y[1:])])
        val.append(np.mean((80 - a) ** 2 - (np.array([80.8, 78.5]) - a) ** 2))
    np.testing.assert_allclose(
        [min(val), max(val)], [z["lower"], z["upper"]], atol=1.0e-8
    )
    assert limits(b, m, d, 1, 5)["sites"] == 0


def test_equal_site_weighting_and_point_value():
    m = np.full((275, 2, 90), 40.0)
    b = m.copy() + 5.0
    m[:, 0, :] += 5
    target = np.full((3, 365, 2), 41.0)
    target[:, 180:, 1] = np.nan
    z = limits(b, m, target, 90, 90)
    assert z["sites"] == 2 and z["records"] == 365
    assert z["half_rmse"] == 2.5
    for k in ("lower", "upper", "dry_gain", "half_gain", "saturated_gain"):
        assert np.isclose(z[k], 7.5)
