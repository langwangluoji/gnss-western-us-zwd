"""CPU tests for the native Gaussian difference laws and their public scores."""

import hashlib
import json

import numpy as np
import pytest
import torch

import joint_diagnostic as jd
from real_models import core


def test_memory_matches_training_temporal_copula():
    rng = np.random.default_rng(7)
    f = rng.normal(size=(3, 10, 7, 16)) * 0.10
    rho = rng.uniform(0.1, 0.97, (3, 10, 7))
    actual = jd.correlation(f[..., 0, :], f[..., 6, :], rho)
    expected = core.temporal(torch.from_numpy(rho), torch.from_numpy(f), 6)
    np.testing.assert_allclose(actual, expected.numpy()[..., 0], atol=1e-13)
    rho[..., 0] = 0
    np.testing.assert_array_equal(
        actual, jd.correlation(f[..., 0, :], f[..., 6, :], rho)
    )
    rho[..., 2] = 0
    np.testing.assert_allclose(
        jd.correlation(f[..., 0, :], f[..., 6, :], rho),
        jd.correlation(f[..., 0, :], f[..., 6, :]),
    )


def test_independent_shared_and_local_terms():
    a = np.array([[0.3, 0.4]])
    b = np.array([[-0.3, -0.4]])
    np.testing.assert_allclose(jd.correlation(a, b), -0.25)
    r = np.full((1, 7), 0.5)
    np.testing.assert_allclose(jd.correlation(a, b, r), -0.25 + 0.75 / 64)
    assert jd.difference_sd(3, 4, 0) == 5
    assert jd.difference_sd(3, 4, 0.5) == pytest.approx(np.sqrt(13))
    assert jd.difference_sd(3, 4, -0.5) == pytest.approx(np.sqrt(37))
    with pytest.raises(ValueError):
        jd.correlation(a, b, r[:, 1:])


def test_cross_lead_uses_both_orders_without_local_memory(monkeypatch):
    monkeypatch.setattr(jd, "CASES", {"cross06": 2})
    panel = {
        "cross06": (np.array([0, 1]), np.array([1, 0]), 0, 6, np.ones((1, 2), bool))
    }
    e = np.zeros((6, 1, 2, 7))
    e[..., 0] = [1, 3]
    e[..., 6] = [5, 8]
    f = np.zeros((6, 1, 2, 2, 16))
    f[..., 0] = [[0.2, 0.3], [0.4, 0.5]]
    s = np.ones_like(e)
    native, independent = jd.rows("synthetic", panel, e, s, s * 0.9, f)
    assert native["cases"] == 2 and native["records"] == 12
    assert native["corr_mean"] == pytest.approx((0.2 * 0.5 + 0.4 * 0.3) / 2)
    assert (
        native["rmse_mm"]
        == independent["rmse_mm"]
        == pytest.approx(np.sqrt((49 + 4) / 2))
    )
    assert independent["sigma_rms_mm"] == pytest.approx(np.sqrt(2))
    assert native["sigma_rms_mm"] == pytest.approx(np.sqrt(2 * (1 - 0.11)))


def test_archived_aggregates():
    audit = json.loads((jd.OUT / "audit.json").read_bytes())
    assert audit["exact_replays"] == 12
    for root, group in ((jd.HERE.parent, "sources"), (jd.OUT, "files")):
        for name, expected in audit[group].items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected
    rows = jd.read_table(jd.OUT / "differences.csv")
    for row in rows:
        for key in row.keys() - {"model", "contrast", "law"}:
            row[key] = float(row[key])
        assert row["cases"] == jd.CASES[row["contrast"]]
        assert row["records"] == row["cases"] * 6
        assert row["coverage50"] <= row["coverage90"] <= row["coverage95"]
    jd.check_history(rows)
