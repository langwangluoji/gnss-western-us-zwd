"""CPU checks with synthetic residuals only."""

import numpy as np
import pytest

from temporal_decomposition import compare, components


def test_unequal_months_and_empty_month():
    e = np.array([[[[1.0, np.nan], [3.0, np.nan], [8.0, 4.0], [np.nan, 4.0]]]])
    rmse, parts = components(e, [1, 1, 2, 2])
    np.testing.assert_allclose(rmse.ravel(), [np.sqrt(74 / 3), 4])
    np.testing.assert_allclose(parts[:, 0, 0], [[16, 16], [8, 0], [2 / 3, 0]])


def test_exact_root_decomposition_and_centered_differences():
    rng = np.random.default_rng(6)
    a, b = rng.normal(size=(2, 2, 3, 7, 5))
    a[..., 0] = b[..., 0] = 0
    months = np.array([1, 1, 2, 2, 2, 2, 2])
    out, _ = compare(components(a, months), components(b, months), ["a", "b", "c"])

    def rms(x):
        return np.sqrt((x**2).mean(2))

    def centered(x):
        result = x.copy()
        for key in (1, 2):
            mask = months == key
            result[:, :, mask] -= x[:, :, mask].mean(2, keepdims=True)
        return rms(result)

    assert out["delta_mm"] == pytest.approx((rms(a) - rms(b)).mean())
    assert out["demeaned_delta_mm"] == pytest.approx((a.std(2) - b.std(2)).mean())
    assert out["month_demeaned_delta_mm"] == pytest.approx(
        (centered(a) - centered(b)).mean()
    )
    assert out["tied_codes"] == 1
    assert out["delta_mm"] == pytest.approx(
        out["bias_term_mm"] + out["between_month_mm"] + out["within_month_mm"]
    )


def test_layout_deletion_and_code_counts():
    a = np.zeros((2, 3, 4, 3))
    a[:, :, :, 0] = [0, 0, 0, 0]
    a[:, :, :, 1] = 2
    a[:, :, :, 2] = np.array([1, 3, 8])[:, None]
    b = np.full_like(a, 2)
    months = [1, 1, 2, 2]
    out, rows = compare(components(a, months), components(b, months), ["a", "b", "c"])
    assert out["improved_codes"] == out["worse_codes"] == out["tied_codes"] == 1
    assert out["demeaned_delta_mm"] == 0
    np.testing.assert_allclose([r["delta_mm"] for r in rows], [-1, -1 / 3, 4 / 3])
    np.testing.assert_allclose(
        [r["leave_out_mm"] for r in rows], [1 / 2, 1 / 6, -2 / 3]
    )


def test_invalid_masks_rejected():
    e = np.ones((2, 3, 4, 2))
    e[1, 2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="support"):
        components(e, [1, 1, 2, 2])
