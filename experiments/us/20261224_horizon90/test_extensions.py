"""Numerical and timing checks using analytic or synthetic data."""

import numpy as np
import pandas as pd
import pytest

from daily import T0
from local_pair import daily_pair
from quarters import fixed
from soundings import integrate
from spec import YEARS, Case
from state import calendar
from verification import Panel


def test_integrate_analytic_constant_vapor_ratio():
    # Isothermal exponential pressure, constant e/p, independent quadrature.
    lat, height = 40.0, 95.0
    p = np.geomspace(990.0, 100.0, 1201)
    e = 0.008 * p
    temp = 17.0
    sat = 6.112 * np.exp(17.67 * temp / (temp + 243.5))
    t = temp + 273.15
    phi = np.deg2rad(lat)
    gravity = 9.780327 * (
        1 + 0.0053024 * np.sin(phi) ** 2 - 0.0000058 * np.sin(2 * phi) ** 2
    )
    H = 287.05 * t / (1 - 0.378 * 0.008) / gravity
    z = height + H * np.log(p[0] / p)
    a = np.column_stack(
        [np.ones_like(p), p, z, p * 0 + temp, 100 * e / sat, p * 0 - 999]
    )
    result = integrate(a, height, lat, height)
    exact = 0.001 * H * (22.1 / t + 373900.0 / t**2) * (e[0] - e[-1])
    assert result["qc"] == "pass"
    assert result["integral"] == pytest.approx(exact, rel=1.0e-6)
    low = integrate(a, height - 10, lat, height)
    assert low["integral"] > result["integral"] and low["height_corr"] > 0
    assert integrate(a[:140], height, lat, height)["qc"] == "top"
    assert integrate(a, height - 100, lat, height)["qc"] == "height"
    b = a.copy()
    b[0, 2] = -9999
    out = integrate(b, height, lat, height)
    assert out["fallback"] == 1 and out["integral"] == result["integral"]


def test_matched_launch_day():
    t = pd.date_range("2018-01-01", periods=6, freq="12h")
    obs = pd.DataFrame(
        dict(
            nominal=t,
            release=t - pd.Timedelta(hours=1),
            minutes=-60,
            station="test",
            same_surface=True,
            integral=np.arange(6.0),
            ZWD=np.arange(6.0) + 0.1,
            qc="pass",
        )
    )
    a = daily_pair(obs, True)
    b = daily_pair(obs, False)
    assert len(a) == 2 and len(b) == 3
    np.testing.assert_allclose(a.local, [1.6, 3.6])
    np.testing.assert_allclose(b.igra, [0.5, 2.5, 4.5])
    obs.loc[1, "same_surface"] = False
    assert len(daily_pair(obs, True)) == 1


def test_quarter_days_and_last_year():
    t = np.concatenate([fixed(y) for y in YEARS])
    vals = t[:, None] + np.arange(1, 91)
    assert len(np.unique(vals)) == 16 * 90
    assert T0 + pd.Timedelta(days=int(vals.min())) == pd.Timestamp("2022-01-02")
    assert T0 + pd.Timedelta(days=int(vals.max())) == pd.Timestamp("2025-12-30")
    # A December 31 issue must actually reach March 2026.
    o = calendar(2025, True)
    frame = dict(origins=o, names=np.array(["a"]))
    raw = np.arange(455.0)[:, None]
    p = Panel(Case("original", 2025), length="full", synthetic=(frame, {}, raw))
    assert p.nobs[0] == 365 and p.yday[-1, 0, -1] == 454
    assert T0 + pd.Timedelta(days=int(o[-1] + 90)) == pd.Timestamp("2026-03-31")
