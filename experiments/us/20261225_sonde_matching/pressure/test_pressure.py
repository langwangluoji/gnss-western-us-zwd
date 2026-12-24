from types import SimpleNamespace
import gzip
import numpy as np
import pandas as pd
import pytest
from budget import EVIDENCE, transform, windows, FIELDS
from launches import (
    coefficient,
    surface_values,
    gnss_day,
    observed,
    physics,
    sha,
    M,
    HERE,
)


def test_vertical_sign_and_scale():
    src = SimpleNamespace(lat=45.0, H=800.0, height=770.0)
    rx = SimpleNamespace(lat=45.0, height=780.0)
    a = surface_values(950, 800, 20, 50, 10, src, rx)
    assert a["wet_dz"] > 0 and a["pr"] < 950
    ref = coefficient(45.0, 810)
    assert 2.277 < ref < 2.279 and abs(a["dry"] - a["pr"] * ref) < 1e-10
    rx.height = 770.0
    b = surface_values(950, 800, 20, 50, 10, src, rx)
    assert b["wet_dz"] == 0 and b["pr"] == 950.0
    assert a["dry"] < b["dry"] and 2.2 < b["dry"] - a["dry"] < 2.8
    v, g, n = physics(20, -999, 50, 950, 45)
    assert 293.15 < v < 297 and 9.8 < g < 9.81 and 45 < n < 60


def test_gnss_common_slots():
    header = "+TROP/SOLUTION\n*SITE ___EPOCH____ TROTOT _SIG TRWET TGETOT\n"
    lines = [f" ASDF 18:001:{300*i:05d} {2100.+i} 5 {100.+i} 0\n" for i in range(10)]
    lines[1] = " ASDF 18:001:00300 1900 5 -1 0\n"
    grid = gnss_day(
        gzip.compress((header + "".join(lines) + "-TROP/SOLUTION\n").encode()),
        "ASDF",
        2018,
        1,
    )
    mean = np.mean([100 + i for i in range(10) if i != 1])
    assert np.isnan(grid[1]).all() and np.isnan(grid[10]).all()
    a = observed(grid, 5, mean)
    assert np.isnan(a["seconds"]) and abs(a["T"] - mean - 2000) < 1e-10
    a = observed(grid, 7, mean)
    assert a["sampled_wet"] == 102.0 and a["seconds"] == 180
    with pytest.raises(AssertionError):
        observed(grid, 0, 100)


def test_weighted_identity():
    a = pd.DataFrame(
        dict(
            S=[170.0, 130],
            H=[165.0, 133],
            at_site=[168.0, 130],
            wet_dz=[0.2, -0.1],
            apparent_dry=[2.8, -2.9],
            remaining=[2.0, 0.0],
            factor=[2.28, 2.28],
        )
    )
    a["p_plus"] = a.at_site - a.factor
    a["p_minus"] = a.at_site + a.factor
    v = transform(a)
    assert v["total_bias"] == 1 and v["total_product"] == 17.0
    np.testing.assert_allclose(v["remaining_product"], 5.0)
    np.testing.assert_allclose(
        v["total_product"], v["dry_product"] + v["vertical_product"] + 5
    )
    a.loc[1, "S"] = 1.0
    with pytest.raises(AssertionError):
        transform(a)


def test_missing_days_are_identical():
    d = pd.date_range("2022-01-01", periods=98)
    x = pd.DataFrame({k: np.arange(98, dtype=float) for k in FIELDS}).assign(date=d)
    keep, valid, z = windows(x.drop(index=range(1, 8)), d, 1, 30)
    assert not keep[0] and keep[1] and valid[0].sum() == 24
    assert z.S.iloc[0] == np.mean(np.arange(8, 32))
    np.testing.assert_array_equal(z.H, z.G)


def test_receipts():
    import json

    doc = json.loads((EVIDENCE / "budget.json").read_bytes())
    assert doc["inputs"] == sha(M) and doc["checker"] == sha(HERE / "budget.py")
    for key, ref in doc["tables"].items():
        assert sha(EVIDENCE / (key + ".csv")) == ref
    assert doc["maximum_mm"] < 5.2e-9
