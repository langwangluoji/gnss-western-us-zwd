"""Analytic integrals and independently computed paired station scores."""

import numpy as np
from layers import integrate_to
from vertical_issue import queries
from vertical_score import ByStation
from domain import utc


def test_constant_and_linearly_varying_rate():
    z = np.array([5.0, 11.0, 11.0, 18.0, 44.0, 118.0, 290.0, 700.0, 1300.0])
    slope = 0.00002
    v = 0.079 - slope * z
    for h in [15.0, 57.0, 100.0, 500.0, 610.0, 1000.0]:
        val, gap, left = integrate_to(z, v, 5.0, h)
        expected = (0.079 - slope * 5) * h - 0.5 * slope * h * h
        assert abs(val - expected) < 1e-11 and left >= val and gap > 0
    const = np.full_like(v, 0.068)
    for launch in (-20.0, 0.0, 10.0):
        val, _, _ = integrate_to(z, const, launch, 500.0)
        np.testing.assert_allclose(val, 34.0)
    assert np.isnan(integrate_to(z, v, 400.0, 1000.0)[0])


def test_offset_keeps_grid():
    q = np.random.default_rng(785).standard_normal((33, 8)).astype("f4")
    allsites = queries(q).astype(float).reshape(4, 33, 8)
    z = allsites[:, :, 2] * 3000 - allsites[:, :, 6] * 1000
    np.testing.assert_allclose(z, np.repeat(z[0:1], 4, axis=0), rtol=0, atol=0.0007)
    np.testing.assert_array_equal(
        allsites[:, :, :2], np.repeat(q[None, :, :2], 4, axis=0)
    )


def test_stations_and_seed_order():
    gen = np.random.default_rng(147)
    t = utc("2019-01-01") + gen.integers(0, 365, 1000) * 24
    ids = gen.integers(0, 10, len(t))
    err = gen.uniform(size=(6, len(t)))
    obj = ByStation(t, ids, 2019, draws=7)
    stats, site = obj.score(err)
    idx = (t - utc("2019-01-01")) // (14 * 24)
    for i, b in enumerate(obj.weights):
        cases = np.repeat(np.arange(len(t)), b[idx].astype(int))
        values = []
        for point in range(10):
            row = cases[ids[cases] == point]
            values.append(np.sqrt(np.mean(err[:, row] ** 2, axis=1)).mean())
        np.testing.assert_allclose(stats[i], np.mean(values), atol=1e-12)
        if i == 0:
            np.testing.assert_allclose(site, values)
