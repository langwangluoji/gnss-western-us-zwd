"""Checks on an analytic isothermal layer and a constructed cold sounding."""

from types import SimpleNamespace
import numpy as np
from cold_profiles import layers, gravity, scenario


def test_isothermal_pressure_column():
    t = np.full(10, 270.0)
    p = np.geomspace(1000, 500, 10)
    e = 0.01 * p
    value, dz = layers(p, t, e, 42)
    expected = 287.05 * 270 / (1 - 0.00378) / gravity(42) * np.log(2.0)
    assert abs(dz.sum() - expected) < 1.0e-9
    refr = (22.1 / 270 + 373900 / 270**2) * e
    np.testing.assert_allclose(
        value, dz * 0.0005 * (refr[:-1] + refr[1:]), rtol=1.0e-12
    )


def test_censoring_keeps_all_lower_levels():
    site = SimpleNamespace(lat=36.0, H=31.0)
    p = np.geomspace(1000, 100, 36)
    x = np.zeros((len(p), 6))
    x[0, 0] = 1
    x[:, 1] = p
    x[:, 2] = 31.0
    x[:, 3] = np.maximum(-57.0, 12 - 3 * np.arange(len(x)))
    x[:, 4] = 50.0
    x[:, 5] = -999.0
    east = scenario(x, site, 31.0, "east")
    assert east["reason"] == "pass" and east["inside"] == 1
    np.testing.assert_allclose(east["to100"], east["half"])
    first = np.flatnonzero(x[:, 3] <= -40)[0]
    x[first + 1 :, 4] = -999.0
    japan = scenario(x, site, 31.0, "japan")
    assert japan["reason"] == "pass"
    for k in ["subtotal", "dry", "half", "saturated"]:
        assert np.isclose(east[k], japan[k])
    assert japan["dry"] < japan["half"] < japan["saturated"]
    x = x[:-1]
    assert scenario(x, site, 31.0, "japan")["reason"] == "pressure_100"
