"""Independent checks for the two readings of meteorological layers."""

import numpy as np
import pytest
from profile_reading import partial, storage, semantics, pooled
from vertical_score import ByStation
from domain import utc


def test_signed_and_partial_layer_constant():
    for offset in (-11, 0, 19):
        z = np.array([610.0, 610.0 + offset, 713.0, 713.0, 1015.0, 1500.0])
        t = np.full_like(z, 267.0)
        e = np.full_like(z, 11.0)
        u = (22.1 / 267.0 + 373900.0 / 267.0**2) * 11.0 / 1000.0
        col = 96.0 - u * (z - 610.0)
        for d in [100.0, 103.0, 405.0, 500.0, 890.0]:
            assert partial(z, t, e, 610.0, 1, d) == pytest.approx(d * u)
            assert storage(z, col, 1, d) == pytest.approx(d * u)


def test_partially_used_interval_and_stored_telescope():
    z = np.array([0.0, 50.0, 100.0, 140.0, 320.0])
    temp = np.array([275.0, 283.0, 271.0, 262.0, 254.0])
    vapor = np.array([19.0, 14.0, 12.0, 10.0, 5.0])
    u = (22.1 * vapor / temp + 373900.0 * vapor / temp**2) * 1e-3
    col = 102.0 - np.r_[0.0, np.cumsum(u[:-1] * np.diff(z))]
    expected = u[:4] @ np.array([50.0, 50.0, 40.0, 38.0])
    assert partial(z, temp, vapor, 0.0, 0, 178.0) == pytest.approx(expected)
    assert storage(z, col, 0, 178.0) == pytest.approx(expected)
    with pytest.raises(ValueError):
        partial(z, temp, vapor, 0.0, 0, 380.0)


def test_endpoints_require_consecutive_pressure_matches():
    p = np.array([950.0, 850.0, 800.0, 770.0, 720.0])
    t = np.array([296.0, 282.0, 266.0, 254.0, 253.0])
    e = np.array([12.0, 10.0, 6.0, 4.0, 2.0])
    x = np.array(
        [
            [0.0, 289.0, 950.0, 11.0],
            [60.0, 274.0, 850.0, 8.0],
            [90.0, 254.0, 770.0, 3.0],
            [130.0, 252.0, 720.0, 1.0],
        ]
    )
    v = semantics(x, p, t, e)
    np.testing.assert_array_equal(v, [[-7, 0, 7, -1, 0, 1], [0, 0.5, 1, -1, 0, 1]])


def test_pooled_decomposition_across_blocks():
    ts = utc("2019-01-01") + np.arange(70) * 24
    draw = ByStation(ts, np.arange(70) % 4, 2019, 4)
    v = np.cos(ts * 0.002) + 1.1
    results = pooled(draw, v)
    for i, b in enumerate(draw.weights):
        a = np.repeat(v, b[np.arange(70) // 14].astype(int))
        assert np.var(a) == pytest.approx(results["centred"][i])
        assert np.mean(a) ** 2 == pytest.approx(results["squared_bias"][i])
