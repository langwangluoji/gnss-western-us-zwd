"""Numerical checks against the published TU Wien MATLAB implementation."""

import numpy as np
import pytest

import gpt3_baseline as model


def test_askne_example():
    # Example from TU Wien asknewet.m, rounded to 0.0001 m.
    assert round(model.askne_mm(10.9621, 273.8720, 2.8071) / 1000, 4) == 0.1176
    assert model.askne_mm(0, 280, 2) == 0


def test_saastamoinen_units():
    # 251 K gives 1255/T = 5. The result is in millimetres.
    result = model.saastamoinen_mm(e_hpa=np.array([0, 10]), t_k=251)
    np.testing.assert_allclose(result, [0, 114.9885], rtol=0, atol=1e-12)


def test_calendar():
    dates = np.array(["2019-12-31", "2020-01-01", "2020-02-29",
                      "2020-03-01", "2021-01-01"], dtype="datetime64[D]")
    mjd = (dates - np.datetime64("1858-11-17")).astype(float) + 0.25
    phase = (np.array([365, 1, 60, 61, 1]) + 0.25) / 365.25 * 2 * np.pi
    expected = np.column_stack([np.ones(5), np.cos(phase), np.sin(phase),
                                np.cos(phase * 2), np.sin(phase * 2)])
    np.testing.assert_allclose(model._season(mjd), expected, rtol=0, atol=3e-15)


def test_input_checks():
    with pytest.raises(ValueError, match="SHA-256"):
        model._verified(b"invalid grid")
    with pytest.raises(ValueError, match="Non-finite"):
        model.predict(None, 38.5, -115.0, np.nan, 60310)


@pytest.fixture
def grid():
    if not model.DEFAULT_GRID.exists():
        pytest.skip("Run gpt3_baseline.py to obtain the verified TU Wien grid")
    return model.DEFAULT_GRID


def test_tu_wien_grid_and_zenith_delays(grid):
    # Synthetic cases. Reference MATLAB R2024a calculation with it=0:
    # [~,T,~,Tm,e,~,~,la]=gpt3_1_fast(mjd,deg2rad(lat),deg2rad(lon),h,0,grid)
    # [T+273.15,e,Tm,la,1000*asknewet(e,Tm,la), ...
    #  1000*0.002277*(1255/(T+273.15)+0.05)*e] for each location.
    vectors = np.array([
        [33.5, -117.5, 40, 58849, 288.4553581047524, 8.844452078483542,
         275.5682450614489, 3.503608482874308, 79.71679736604081, 88.62609962339569],
        [35, -117, -60, 58908.5, 290.5694759344114, 8.690565780697199,
         273.0494850433111, 3.175330463861922, 85.25841365579588, 86.45767206081642],
        [39.751, -119.13, 2420.3, 58909.66666666667, 272.6070002029345,
         2.775686270629579, 267.0579195998649, 3.043497601108538,
         28.74197530402371, 29.41247026363242],
        [33.66, -114.015, 320, 60309.9993, 287.7271301513302, 5.671889969560016,
         274.5874983886604, 2.670798102546164, 62.94146270304103, 56.97755907176328],
        [38.09, -112.85, 3480, 60676, 267.8701576601418, 1.57040580237145,
         263.7043871579059, 2.88504990991898, 17.13735624519875, 16.93185727680817],
        [31.834, -117.122, 200.5, 60857.25, 289.9537453457712, 13.44715188402963,
         286.0668276146629, 3.652693536271668, 113.0639494764267, 134.0591717620345],
        [47.839, -122.045, 5, 61256.625, 293.8869993832067, 14.09048721325726,
         279.9129951421365, 2.912337224881706, 143.951749128783, 138.6142415836501],
        [45.5, -112.49, 1100, 61344.875, 279.1180735297348, 5.773887576116044,
         264.8972785598791, 2.654673402894896, 66.68229743224434, 59.77091794924968],
    ])
    result = model.predict(grid, *vectors[:, :4].T)
    cols = ("t_k", "e_hpa", "tm_k", "lambda", "gpt3_mm", "saas_mm")
    actual = np.column_stack([result[key] for key in cols])
    np.testing.assert_allclose(actual, vectors[:, 4:], rtol=0, atol=1e-9)


def test_broadcast_across_batches(grid):
    times = np.arange(10924)[:, None] / 24 + 60676.0
    lat = [33.5, 33.5, 33.5]
    lon = [-117.5, 242.5, -117.5]
    height = [0, 0, 1500]
    results = model.predict(grid, lat, lon, height, times)
    individual = model.predict(grid, lat[2], lon[2], height[2], times[-1, 0])
    for key, values in results.items():
        assert values.shape == (len(times), len(lat))
        np.testing.assert_allclose(values[:, 0], values[:, 1])
        np.testing.assert_allclose(values[-1, 2], individual[key])
    for key in ("e_hpa", "saas_mm", "gpt3_mm"):
        assert (results[key][:, 0] > results[key][:, 2]).all()
