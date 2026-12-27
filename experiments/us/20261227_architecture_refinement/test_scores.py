"""Synthetic checks of development masks, weights and paired intervals."""

from contextlib import nullcontext

import scores as s
import numpy as np
import pytest


def test_nearest_distinct_reporting_groups():
    # Two aliases point east. A ninth code in the same group points west.
    q = np.zeros((1, 2))
    g = np.array([[2, 0], [1, 0], [-3, 0], [-4, 0], [-5, 0],
                  [-6, 0], [-7, 0], [-8, 0], [-9, 0], [-10, 0]]) / 1000
    groups = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 0])
    active = np.ones((5, len(g)), bool)
    active[1, 1] = False
    active[2, :2] = False
    active[3, 2] = False
    active[4, :] = False
    d, a = s.support(q, g, groups, active)
    np.testing.assert_allclose(d[:, 0], [1, 2, 3, 1, np.inf])
    np.testing.assert_allclose(a[:, 0], [.75, .75, 1, np.nan, np.nan])
    # Eight equally spaced reports have no resultant direction.
    theta = np.arange(8) * np.pi / 4
    g = np.column_stack([np.cos(theta), np.sin(theta)])
    _, a = s.support(q, g, np.arange(8), np.ones((1, 8), bool))
    np.testing.assert_allclose(a, 0, atol=1e-14)


def test_station_then_layout_and_record_metrics():
    x = np.array([[3., -5.], [4., np.nan]])
    e = x[..., None] + np.arange(7)
    row = s.details(e, (np.array([0]), np.array([1])))
    assert row["n"] == 3 and row["sites"] == 2
    assert row["spatial_n"] == 1 and row["spatial"] == 8
    assert row["increment_n"] == 18 and row["increment"] == 1
    np.testing.assert_allclose([row[k] for k in ("micro", "bias", "mae", "p90", "p95")],
                               [np.sqrt(50/3), 2/3, 4., 4.8, 4.9])
    grouped = list(s.strata(x, {"block": np.zeros((2, 1)), "height": np.arange(2)}))
    assert [r["n"] for r in grouped] == [3, 2, 1]
    assert [r["sites"] for r in grouped] == [2, 1, 1]
    expected = (np.sqrt(12.5) + 5) / 2
    assert grouped[0]["macro"] == pytest.approx(expected)
    assert s.direct(np.stack([e, 2 * e]))[:, 0].mean() == pytest.approx(1.5 * expected)


def test_candidate_alignment_and_mask(monkeypatch):
    ts, layouts = np.array([42, 43]), ["layout"]
    observed = np.ones((2, 1, 7), bool)
    observed[0, 0, 0] = False
    packet = dict(errors=np.where(observed[None], 1., np.nan), origins=ts, layouts=layouts)
    monkeypatch.setattr(s, "digest", lambda p: "stub")
    monkeypatch.setattr(s.np, "load", lambda p: nullcontext(packet))
    assert s.errors("bearing", 17, ts, layouts, observed)[1] == "stub"
    with pytest.raises(AssertionError):
        s.errors("bearing", 17, ts[::-1], layouts, observed)
    with pytest.raises(AssertionError):
        s.errors("bearing", 17, ts, ["wrong"], observed)
    for bad in [1., np.inf]:
        packet["errors"][0, 0, 0, 0] = bad
        with pytest.raises(ValueError, match="support"):
            s.errors("bearing", 17, ts, layouts, observed)


def test_common_paired_family():
    rng = np.random.default_rng(17)
    base = rng.normal(10., 1., (101, 2, 8))
    change = rng.normal(0., .1, (101, 2, 8))
    ci = s.intervals({"111": base, "x": base + change, "y": base - change * 2})
    primary = ci[(ci.sampling == "two_way") & (ci.endpoint == "now")]
    np.testing.assert_allclose(primary.estimate, [change[0, 0, 0], -2 * change[0, 0, 0]])
    critical = np.quantile(np.abs(change[1:, 0, 0] - change[0, 0, 0]), .95)
    np.testing.assert_allclose(primary.sim_hi - primary.estimate, [critical, 2 * critical])
    assert ci.sim_hi.count() == 2 and (ci.valid_draws == 100).all()
    assert (s.intervals({"111": base}).estimate == 0).all()
