"""Physical and support checks for the joined wet column."""

import numpy as np
from reintegrate import join_profile, layer_data, lower, wet, gravity


def column():
    # Surface, upper boundary used by the local table, and two upper levels.
    a = np.array(
        [
            [1, 1000, 30, 20, 66, 5],
            [0, 900, 910, 14, 50, 11],
            [0, 600, 4200, -8, 30, 25],
            [0, 190, 12100, -52, 10, 26],
        ],
        float,
    )
    return layer_data(a, 35.0)


def test_wet_is_mm_per_m_and_monotone():
    assert 0.032 < wet(300.0, 8.0) < 0.035
    assert wet(280.0, 8.0) > wet(300.0, 8.0) > wet(300.0, 6.0)
    assert wet(290.0, 0.0) == 0
    assert 9.80 < gravity(45.0) < 9.81


def test_full_layer_when_no_separate_station_row():
    p, t, e, dw = column()
    x = np.column_stack(
        ([30, 910, 4200], 0.5 * (t[1:] + t[:-1]), p[:3], 0.5 * (e[1:] + e[:-1]))
    )
    assert lower(x, 35)[0] == "height"
    result, errors = join_profile(x, 35, p, t, e, dw, 30)
    assert result["first60"] == 0 and result["surface_row"] == 1
    assert result["comparable"] == 2
    np.testing.assert_allclose(errors[:, [1, 4]], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(result["joined"] - result["partial"], dw[2])
    # Even a very thick first layer needs height AND pressure agreement.
    assert join_profile(x, 35, p, t, e, dw, 10)[0]["status"] == "height"
    x[0, 2] -= 1.0
    assert join_profile(x, 35, p, t, e, dw, 30)[0]["status"] == "height"


def test_station_to_launch_has_sign_and_upper_match_is_required():
    p, t, e, dw = column()
    x = np.array(
        [
            [40.0, 292.0, 999.0, 11.0],
            [30.0, 289.0, 1000.0, 9.0],
            [910.0, 280.0, 900.0, 6.0],
        ]
    )
    d, _ = join_profile(x, 35, p, t, e, dw, 30)
    np.testing.assert_allclose(
        d["joined"], -10.0 * wet(292.0, 11.0) + 880.0 * wet(289.0, 9.0) + sum(dw[1:])
    )
    assert d["upper"] > 0 and d["surface_row"] == 0
    x[-1, 2] = 899.95
    assert join_profile(x, 35, p, t, e, dw, 30)[0]["status"] == "top_pressure"
    x[1, 2] = np.nan
    assert lower(x, 35)[0] == "missing"


def test_layer_sum_constant_isothermal_column():
    # At RH=0, no valid level has nonzero wet refractivity.
    a = np.array(
        [
            [1, 1000, 0, 10, 0, -999.9],
            [0, 500, 5000, 10, 0, -999.9],
            [0, 180, 12000, 10, 0, -999.9],
        ],
        float,
    )
    p, t, e, dw = column()
    assert np.all(dw > 0)
    assert not layer_data(a, 35.0)[-1].any()
