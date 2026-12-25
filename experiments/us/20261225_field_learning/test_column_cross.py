"""Numerical checks independent of the IGRA files."""

import numpy as np
import pytest

from column_cross import crossed, decomposition, score
from vertical_score import ByStation, LEVELS
from domain import utc


def test_crossing():
    x = np.array([60.0, 100.0, 90.0, 200.0])[None, :, None]
    y = np.array([58.0, 90.0, 105.0, 185.0])[None, :, None]
    a = x * np.exp(-np.asarray(LEVELS) / 2200.0)
    b = y * np.exp(-np.asarray(LEVELS) / 1300.0)
    low, up = crossed(a, b)
    np.testing.assert_allclose(low["01"], x[..., 0] * (1 - np.exp(-500 / 1300.0)))
    np.testing.assert_allclose(up["10"], y[..., 0] * np.exp(-500 / 2200.0))
    c, d = crossed(b, a)
    for k, q in (("00", "11"), ("10", "01"), ("11", "00"), ("01", "10")):
        np.testing.assert_allclose(c[k], low[q])
        np.testing.assert_allclose(d[k], up[q])
    with pytest.raises(ValueError):
        crossed(a, b[:, :2])
    a[0, 1, 0] = 0
    with pytest.raises(ValueError):
        crossed(a, b)


def test_two_orders():
    g = np.arange(61.0)
    field = {"00": g, "10": g + 0.3, "01": g - 1, "11": g - 0.8}
    result = decomposition(field)
    np.testing.assert_allclose(result["ground"], 0.25)
    np.testing.assert_allclose(result["fraction"], -1.05)
    np.testing.assert_allclose(result["interaction"], -0.1)
    assert np.allclose(result["total"], -0.8)
    with pytest.raises(ValueError):
        decomposition({"00": g})


def test_macro_omission_and_order():
    rng = np.random.default_rng(32610)
    ages = np.arange(360) * 24 + utc("2019-01-01")
    st = rng.choice([1, 2, 5, 8], len(ages), p=[0.5, 0.1, 0.3, 0.1])
    sampler = ByStation(ages, st, 2019, draws=400)
    a = rng.uniform(60, 90, size=(6, len(ages), 1)) * np.exp(
        -np.asarray(LEVELS) / 1800.0
    )
    b = rng.uniform(55, 100, size=(6, len(ages), 1)) * np.exp(
        -np.asarray(LEVELS) / 2400.0
    )
    y = rng.normal(17, 5, len(ages))
    d = crossed(a, b)[0]
    tab = score(sampler, d, y).set_index("name")
    direct = {}
    for key, v in d.items():
        direct[key] = np.array(
            [
                np.mean(np.sqrt(np.mean((v[:, st == s] - y[st == s]) ** 2, axis=1)))
                for s in np.unique(st)
            ]
        )
        assert abs(tab.loc[key, "estimate"] - direct[key].mean()) < 1e-10
    x = direct["11"] - direct["00"]
    loo = [np.delete(x, i).mean() for i in range(len(x))]
    np.testing.assert_allclose(
        [tab.loc["total", "omit_min"], tab.loc["total", "omit_max"]],
        [min(loo), max(loo)],
    )
