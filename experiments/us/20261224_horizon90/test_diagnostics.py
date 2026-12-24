"""Checks of the decomposition, timing, support and probability evaluation."""

import numpy as np
import pytest
from diagnostics import attribution, centered, parts, latency, rotations
from probability import GRID, NAMES
from scipy.special import ndtri
from test_verification import ExamplePanel
from validate_hourly import score_hourly
from validate_laws import assess


def test_decomposition():
    p = ExamplePanel()
    p.predictors.update({"fast_only": p.pred("split"), "prior_year": p.pred("season")})
    p.manifest.update(variants=list(p.predictors))
    rows = attribution(p)
    z = [
        i
        for i in rows
        if i["endpoint"] == "D1-90"
        and i["baseline"] == "season"
        and i["model"] == "split"
    ][0]
    assert np.isclose(z["reduction"], z["d1_7"] + z["d8_30"] + z["d31_90"])
    assert np.isclose(z["reduction"], z["seasonal_mse"] - z["model_mse"])
    rng = np.random.default_rng(22)
    x = rng.normal(size=(15, 3))
    d = rng.normal(size=(15, 3, 3))
    d[..., 2] = 0
    a = parts(x, d, np.ones_like(x, bool))
    assert a["d31_90"] == 0


def test_equal_dates_and_earlier_issues():
    rng = np.random.default_rng(33)
    e = rng.normal(size=(4, 20, 3))
    u = rng.normal(size=(20, 3)) * 3
    valid = rng.random(e.shape) > 0.2
    exact = centered(e, e + u, valid)
    assert exact["mse"] < 1.0e-20 and np.isclose(exact["correlation"], 1.0)
    assert exact["raw_mse_reduction"] < 0
    p = ExamplePanel()
    p.predictors["split"] = np.broadcast_to(np.arange(1, 91), p.yday.shape) + 20.0
    rows = latency(p)
    row = [x for x in rows if x["delay"] == 7 and x["endpoint"] == "D30"][0]
    expected = p.yday[7:, :, 29] - 57.0
    expected[:, p.nobs < 180] = np.nan
    manual = np.nanmean(
        np.sqrt(
            np.nansum(expected**2, axis=0) / np.maximum(1, np.isfinite(expected).sum(0))
        )[p.nobs >= 180]
    )
    assert np.isclose(manual, row["earlier"])
    assert len(rotations(p)) == 5 * (7 + 30 + 90)


def test_windows_and_path():
    p = ExamplePanel()
    p.y[:, 1:5] = 96
    p.f["scale"] = np.full_like(p.y, 10.0)
    law = {
        "q": np.tile(ndtri(GRID), (len(NAMES), 1)),
        "rms": np.ones(len(NAMES)),
        "path": np.arange(4.0) + 2,
    }
    rows, day, paths, v = assess(p, "season", law, True)
    assert len(day) == 90 and len(paths) == 12 and v.shape == p.count.shape
    for k in paths:
        assert k["fraction_days"] >= k["all_days"] - 1.0e-9
    for k in rows:
        assert k["is90"] >= k["width90"] and k["crps"] >= 0
        if k["endpoint"] == "D1-90" and k["law"] == "empirical":
            assert k["cover90"] > 0.5


def test_sounding_hour_bins(monkeypatch):
    import validate_hourly

    monkeypatch.setattr(validate_hourly, "REPS", 32)
    y = np.zeros((365 * 4, 4, 7))
    y[::2] = np.nan
    models = {
        "model": np.ones_like(y),
        "hold": np.ones_like(y) * 1.5,
        "krige": np.ones_like(y) * 2,
    }
    result, sample, point = score_hourly("release", 2024, y, models, 4)
    assert (result.records == 730 * 4).all()
    np.testing.assert_allclose(sample["hold"] - sample["model"], 0.5)
    np.testing.assert_allclose(point["krige"] - point["model"], 1.0)


@pytest.mark.parametrize("year", [2022, 2024, 2026])
def test_partial_extension(year):
    from recent2026 import ORIG
    from daily import timeidx
    from verification import support_year

    assert support_year(2026) == 334 and len(ORIG) == 244
    assert ORIG[-1] == timeidx("2026-09-01")
    assert ORIG[-1] + 90 == timeidx("2026-11-30")
    if year in (2022, 2024):
        assert support_year(year) == 365 + (year == 2024)


def test_calendar_changes_and_weekly():
    from calendar_test import comparable, reassign, shuffle, weekly
    from diagnostics import matched

    ps = [ExamplePanel(y, 6) for y in range(2022, 2026)]
    for p in ps:
        p.y[:, 1:4] = 105.0
        p.predictors.update(
            aligned=p.pred("season"),
            aligned_fast=p.pred("split"),
            innovation=p.pred("split"),
            ridge=p.pred("split"),
            fast_only=p.pred("split"),
            prior_year=p.pred("season"),
            terrain=p.pred("season"),
            terrain_fast=p.pred("split"),
            free=p.pred("split"),
        )
        p.manifest.update(variants=list(p.predictors))
    assert len(comparable(ps, "D30")[0]) < 275
    assert len(matched(ps)) > 10
    rows = shuffle(ps)
    assert all(1 <= item["rank"] <= 24 for item in rows)
    curves = weekly(ps[0])
    assert (
        len(curves) == 13 * 10
        and curves[-1]["start"] == 85
        and curves[-1]["stop"] == 90
    )
    x = np.random.default_rng(52).normal(size=(4, 160, 3))
    score = reassign(x, x, np.ones((160, 3), bool))
    assert score["rank"] == 1 and np.isclose(score["skill"], 1.0)


def test_geographic_mask_counts():
    from spec import Case
    from products import properties
    from season import xy
    from scipy.spatial.distance import cdist
    from pathlib import Path
    from daily import OUT
    from strata import splits
    from types import SimpleNamespace

    if not Path(OUT / "srtm_strata.csv").exists():
        pytest.skip("Optional static DEM derivative")
    for region, n in [("original", 222), ("additional", 100)]:
        c = Case(region, 2022)
        r = properties("references")
        q = c.query()
        d = cdist(xy(q), xy(r)).min(1)
        panel = SimpleNamespace(
            case=c,
            names=q.station.values,
            n=2,
            f={
                "nominal_km": d,
                "nearest_km": np.stack([d, d]),
                "density": np.ones((2, n, 4)),
            },
        )
        a = splits(panel)
        assert all(len(v) == n for v in a.values())
        assert np.array_equal(a["active_nearest_km"] == "<25", d < 25)
