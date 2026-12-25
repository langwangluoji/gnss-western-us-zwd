import numpy as np
import pytest
import wind_profiles as wind
from wind_issue import select_times, ground


def test_igra_bytes_and_direction_of_motion():
    rows = [
        b"21     0 100000B    0   200B  500   100    90    10 ",
        b"20    31  97500   200B  175B  575    82     0     8 ",
        b"30     0 -9999 -9999 -9999 -9999 -9999   123   123 ",
    ]
    levels = wind.pressure_data(rows)
    np.testing.assert_allclose(
        levels, [[1, 1000, 0, 20, 50, 10, 90, 10], [0, 975, 200, 17.5, 57.5, 8.2, 0, 8]]
    )
    np.testing.assert_allclose(
        wind.wind_from([0, 90, 180, 270, 360], [10] * 5),
        np.array([[0, -1], [-1, 0], [0, 1], [1, 0], [0, -1]]) * 3.6,
        atol=1e-13,
    )


def test_log_pressure_coverage_and_duplicates():
    p = np.array([1000, 950, 900, 900, 850, 800, 750, 600])
    a = np.zeros((len(p), 8))
    a[:, 1] = p
    a[:, 6] = [90, -9999, 270, 180, 360, 0, 180, 0]
    a[:, 7] = [10, 10, 10, 100, -8888, -9999, -9999, 0]
    q = np.array([1030.0, 1000.0, np.sqrt(900000), 900.0, 800.0, 750.0, 600.0, 599.0])
    u = wind.at_pressure(a, q)
    assert np.isnan(u[[0, 4, 5, 7]]).all()
    np.testing.assert_allclose(
        u[[1, 2, 3, 6]], [[-3.6, 0], [0, 0], [3.6, 0], [0, 0]], atol=2e-12
    )
    assert np.isnan(wind.at_pressure(a[:0], q)).all()


def test_integrate_product_not_product_of_means():
    dz = np.array([100.0, 200.0, 300.0, 400.0])
    rate = np.array([4.0, 2.0, 1.0, 1.0, 1.0]) * 0.01
    u = np.array([[4.0, -2.0], [1.0, -6.0], [np.nan, np.nan], [3.0, -8.0], [5.0, -2.0]])
    v, share, total = wind.weighted(rate, dz, u)
    expected = (np.array([9.0, -10.0]) + np.array([16.0, -20.0])) / 7.0
    np.testing.assert_allclose(v, expected)
    assert share == pytest.approx(7 / 13) and total == pytest.approx(13)
    u[:] = np.nan
    v, share, total = wind.weighted(rate, dz, u)
    assert np.isnan(v).all() and share == 0 and total == pytest.approx(13)
    with pytest.raises(ValueError):
        wind.weighted(rate, -dz, u)


def test_projection_ellipsoidal_lambert():
    # Independent centred difference of PROJ at geodesic +/-20 m displacements.
    J = wind.grid_matrix(32.2278, -110.9558)
    np.testing.assert_allclose(
        J, [[0.99335051, -0.06938397], [0.06938397, 0.99335051]], atol=6e-9
    )
    J = wind.grid_matrix(np.array([30, 45]), np.array([-117.5, -117.5]))
    np.testing.assert_allclose(J, [np.eye(2)] * 2, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(J), [1, 1], atol=1e-14)


def test_origin_lock_and_ground_subset():
    sample = dict(
        sites=["a", "b"],
        q=np.arange(64).reshape(8, 8),
        ts=np.array([8590, 8600]),
        start=0,
        z=np.zeros((8760, 6)),
    )
    prior = ground(sample, 6)
    np.testing.assert_array_equal(prior["ts"], [8584, 8594])
    np.testing.assert_array_equal(prior["q"], sample["q"][:2])
    np.testing.assert_array_equal(sample["ts"], [8590, 8600])
    np.testing.assert_array_equal(select_times(sample["ts"], [8600]), [1])
    with pytest.raises(ValueError):
        select_times(sample["ts"], [8595])
    with pytest.raises(ValueError):
        select_times(sample["ts"], [8601])
    with pytest.raises(ValueError):
        ground(sample, 5)
