import numpy as np
import pandas as pd
from scipy.special import ndtri
from test_score_calendar import synthetic
from support_calendar import subset_years, paired
from score_uncertainty import calculate, METRICS
from observing_days import reassess
from probability import GRID
from regional_law import WINDOWS, LAWS
from contributions import corrections
from score_calendar import processing, summarize_periods
from contrast_score import score
from contrast_state import POINT
from archive_design import YEARS, DOMAINS
from paired_calendar import describe


def test_support_draws(tmp_path):
    rng = np.random.default_rng(232)
    u = rng.normal(size=(4, 9, 2))
    x = u[:, :, None, :] + rng.normal(size=(4, 9, 120, 2))
    keys = [("a", "b", "D1"), ("a", "b", "D1-90")]
    f = paired(u, x, keys, tmp_path, "test", "test")
    original = describe(
        u.mean(0),
        x.mean(0),
        [("equal", *t) for t in keys],
        90,
        "test",
        ("combined", "years"),
        True,
    )
    pd.testing.assert_frame_equal(f[original.columns], original)
    x[0, 0, :6] = np.nan
    a, b, d = subset_years(u, x)
    assert d.shape == (4, 9, 114, 2) and np.isfinite(d).all()
    u[1, 6] = np.nan
    f = paired(u, x, keys, tmp_path, "test", "test", True)
    assert (f.years == 8).all() and "y2023" not in f
    x[1, 5, :60] = np.nan
    assert paired(u, x, keys, tmp_path, "test", "test") is None


def grids():
    a = np.tile(ndtri(GRID), (len(WINDOWS), 1))
    return {k: (a if k != "strata" else np.tile(a, (4, 1, 1))) for k in LAWS}


def test_common_incomplete_year():
    p = synthetic()
    p.y[::28] = np.nan
    p.nobs = np.isfinite(p.y).sum(0)
    rows, v, d = calculate(p, grids(), reps=11)
    assert np.isnan(v).all() and np.isnan(d).all() and not any(r["paths"] for r in rows)
    vals = reassess(p, grids())
    assert len(vals) == len(WINDOWS) * len(LAWS) and min(r["paths"] for r in vals) > 0
    assert all(np.isfinite(r["crps"]) for r in vals)
    assert all(
        r["mode"] == "standard" or r["endpoint"] != "D1-90" for r in corrections(p)
    )
    a = np.full((p.n, p.m), 0.5 / 15.0)
    z = {k: a for k in POINT}
    z.update(var_base=a * 8.0, var_previous=a * 8.0, var_current=a * 8.0)
    t, l, u, draw = score(p, z, reps=11)
    assert np.isnan(u).all() and np.isnan(draw).all()
    assert all(q["records"] == 0 for q in l)
    a = processing(p)[0][0]
    j = a[(a.model == "calendar") & (a["mode"] == "complete") & (a.endpoint == "D1-90")]
    test = pd.concat(
        [j.assign(panel=r, year=y) for r in DOMAINS for y in YEARS], ignore_index=True
    )
    result = summarize_periods(test, ["endpoint"])
    assert result.rmse.isna().all() and (result.years == 0).all()


def test_full_support_scores_match():
    p = synthetic()
    p.y[:] = np.nan_to_num(p.y, nan=98.0)
    p.nobs = np.isfinite(p.y).sum(0)
    a, _, _ = calculate(p, grids(), reps=10)
    b = reassess(p, grids())
    for r, s in zip(a, b, strict=True):
        assert r["endpoint"] == s["endpoint"] and r["law"] == s["law"]
        assert r["paths"] == s["paths"]
        for k in METRICS:
            np.testing.assert_allclose(r[k], s[k], atol=1.0e-8)
