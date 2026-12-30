"""Population-level tests for late observations, four cells and storage."""
from itertools import product

import numpy as np
import pytest
from scipy.special import roots_hermitenorm

from theory_check import CASES, bit_frontier, four_cells, pair_cov, quantized_risk


def mse(y, *inputs):
    """Average over equally probable elementary outcomes by matching all keys."""
    keys = list(zip(*inputs)) if inputs else [()] * len(y)
    out = np.array([np.mean([v for v, k in zip(y, keys) if k == key]) for key in keys])
    return np.mean((y - out)**2)


def test_sufficient_before_vs_after():
    a, b = np.array(list(product((-1, 1), repeat=2))).T
    for y, expected in [(a*b, 1), (a+b, 0)]:
        j = mse(y, a) - mse(y, a, b) - mse(y) + mse(y, b)
        np.testing.assert_allclose(j, expected)
    # A constant cache loses no information before B, and one unit afterwards.
    assert mse(a*b, a) == mse(a*b) == 1
    assert mse(a*b, a, b) == 0 < mse(a*b, b)
    # When the same reading arrives again the order is reversed.
    assert mse(a, a) - mse(a, a, a) - mse(a) + mse(a, a) == -1
    assert mse(a, a) == 0 < mse(a)
    assert mse(a, a, a) == mse(a, a) == 0


def test_exact_bit_costs():
    for n, bell in [(1, 2), (2, 15), (3, 4140)]:
        for row in bit_frontier(n):
            assert row["partitions"] == bell
            np.testing.assert_allclose(row["best_mse"], row["risk_lower"])
            np.testing.assert_allclose(row["best_mse"], row["keep_coordinates_mse"])
    with pytest.raises(ValueError):
        bit_frontier(4)


def test_common_covariance_and_reflection():
    # Independently reconstruct the leading covariance from the physical separation.
    k = pair_cov(**CASES["east"])
    assert np.isclose(k[0, 0, 1], 400*np.exp(-1/12))
    np.testing.assert_allclose(pair_cov((-18, 0), (18, 0)), k[::-1])
    # Independent opposing fields have no cross term.
    factors = np.column_stack([np.linalg.cholesky(m) for m in k]) / np.sqrt(2)
    np.testing.assert_allclose(factors @ factors.T, k.mean(0))
    bad = k.copy()
    bad[0, 0, 0] += 1
    with pytest.raises(ValueError, match="marginals"):
        four_cells(bad)


def test_all_pairs_have_two_numerical_checks_and_risk_monotonicity():
    for name, case in CASES.items():
        r = four_cells(pair_cov(**case))
        assert r["direct_check_abs"] < 1e-8, name
        assert r["J_M_cubic_lower"]-1e-9 <= r["J_M"] <= r["J_M_oracle_upper"]+1e-9
        assert r["R11_M"] <= r["R11_G"]+1e-9 <= min(r["R01"], r["R10"])+1e-8
        np.testing.assert_allclose(r["J_M"] - r["J_G"], r["nonlinear_gain"], atol=1e-9)


def test_fixed_site_changes_sign_across_laws_and_memory_choice():
    east, west = [four_cells(pair_cov(**CASES[i])) for i in ("east", "west")]
    for key in ("R00", "R10", "R01"):
        np.testing.assert_allclose(east[key], west[key])
    assert east["J_M_cubic_lower"] > 3 > 0 > east["J_G"]
    assert west["J_M"] < 0
    np.testing.assert_allclose(east["J_M"], 11.8227218, atol=1e-7)
    for law in ("M", "G"):
        gap = east["J_" + law] - west["J_" + law]
        np.testing.assert_allclose(gap, west["R11_" + law] - east["R11_" + law])
        assert (gap > 0) == (law == "M")
    assert four_cells(pair_cov(**CASES["middle"]))["J_M_oracle_upper"] < 0
    assert four_cells(pair_cov(**CASES["both_positive"]))["J_G"] > 0


def test_contrast_has_no_marginal_value_but_positive_joint_value():
    z = four_cells(pair_cov(**CASES["contrast"]))
    for key in ("R01", "R10", "R11_G"):
        np.testing.assert_allclose(z["R00"], z[key])
    assert z["J_M_cubic_lower"] > 2
    for key in ("contrast_static", "perpendicular"):
        np.testing.assert_allclose(four_cells(pair_cov(**CASES[key]))["nonlinear_gain"], 0,
                                   atol=1e-12)


def test_cubic_lower_bound_by_independent_polynomial_least_squares():
    nodes, weights = roots_hermitenorm(5)
    pts = np.array(list(product(nodes, repeat=3)))
    w = np.prod(list(product(weights, repeat=3)), axis=1) / (2*np.pi)**1.5
    sw = np.sqrt(np.tile(w/2, 2))
    for key in ("east", "older", "contrast"):
        k = pair_cov(**CASES[key])
        a, b, y = np.vstack([pts @ np.linalg.cholesky(m).T for m in k]).T
        x = np.column_stack((a, b, a**3, a*a*b, a*b*b, b**3))
        beta = np.linalg.lstsq(x * sw[:, None], sw*y, rcond=None)[0]
        risk = np.sum((sw * (y - x@beta))**2)
        z = four_cells(k)
        np.testing.assert_allclose(z["R10"]-risk-z["R00"]+z["R01"],
                                   z["J_M_cubic_lower"], atol=1e-9)


def test_bin_discretization_order_and_gaussian_bound():
    for key in ("east", "west", "contrast"):
        k = pair_cov(**CASES[key])
        r = four_cells(k)
        for law in ("M", "G"):
            risk = np.array([quantized_risk(k, b, law == "G") for b in range(6)])
            np.testing.assert_allclose(risk[0], r["R01"])
            assert np.max(np.diff(risk)) < 1e-9
            assert risk[-1] >= r["R11_" + law] - 1e-9
            if law == "G":
                low = r["R11_G"] + (r["R01"] - r["R11_G"]) * 4.**(-np.arange(6))
                assert np.all(risk >= low - 1e-9)
    k = pair_cov(**CASES["east"])
    np.testing.assert_allclose(quantized_risk(k, 1, with_b=False),
                               k[0, 2, 2] - 2/np.pi * k[:, 0, 2].mean()**2/k[0, 0, 0])


def test_optimal_choice_within_two_fixed_encoders_reverses():
    east, west = [pair_cov(**CASES[i]) for i in ("east", "west")]
    assert quantized_risk(east, 1) > quantized_risk(west, 1)
    assert quantized_risk(east, 2) < quantized_risk(west, 2)
    for n in (1, 2, 3):
        np.testing.assert_allclose(quantized_risk(east, n, with_b=False),
                                   quantized_risk(west, n, with_b=False))
        np.testing.assert_allclose(quantized_risk(east, n), quantized_risk(east, n, hermite=False),
                                   atol=1e-8, rtol=0)
