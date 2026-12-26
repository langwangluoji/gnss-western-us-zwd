"""Numerical and cohort checks. No private measurements or GPT3 grid needed."""

import numpy as np
import pandas as pd
import pytest

import gpt3_baseline
from sounding_surface import BASE, saas_mm, surface
from sounding_scores import PANEL, release_mjd, station_metrics, verify


def test_surface_at_dewpoint_zero_c():
    # 10 °C and a 10 °C depression give e(0 °C) = 6.112 hPa, even with missing RH.
    t, e, correction, source = surface([1, 900, 123, 10, -999, 10], 122, 123)
    assert source == "dp" and t == 283.15 and e == 6.112
    assert correction == pytest.approx(0.001 * (22.1 + 373900 / t) * e / t)
    delay = saas_mm(t_k=t, e_hpa=e)
    assert delay == pytest.approx(gpt3_baseline.saastamoinen_mm(e_hpa=e, t_k=t))
    assert 62 < delay < 63


def test_relative_humidity_and_negative_height_segment():
    t, e, adj, source = surface([1, 900, -9999, 0, 50, -999], 122, 121)
    assert source == "rh" and t == 273.15 and e == 3.056 and adj < 0


@pytest.mark.parametrize("row", [
    [2, 900, 120, 0, 50, 0],   # not flagged as ground
    [1, 900, 120, -999, 50, 0],
    [1, 900, 120, 10, -999, -999],
    [1, 900, 120, 10, 50, 10],  # height mismatched to metadata
])
def test_surface_screen(row):
    with pytest.raises(ValueError):
        surface(row, 122, 121)


def test_mjd_and_units():
    d = pd.Series(pd.to_datetime(["2000-01-01 12:00:00", "2000-01-01 12:15:00"]))
    np.testing.assert_allclose(release_mjd(d), [51544.5, 51544.5 + 1/96], atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        saas_mm(t_k=21, e_hpa=8)
    with pytest.raises(ValueError):
        saas_mm(t_k=273, e_hpa=-1)


def test_macro_across_members_not_ensemble():
    error = np.array([[3., 4., 5.], [-3., -4., -5.]])
    metrics = station_metrics(np.array(["a", "a", "b"]), error)
    assert metrics.macro_rmse_mm.mean() == pytest.approx((np.sqrt(12.5) + 5) / 2)
    assert metrics.macro_mae_mm.mean() == 4.25
    assert metrics.macro_bias_mm.mean() == 0


def test_public_intervals_and_matching():
    ci = pd.read_csv(BASE / "sounding_intervals.csv")
    rows = pd.read_csv(BASE / "sounding_metrics.csv")
    verify(ci)
    for (sample, minimum), frame in rows.groupby(["sample", "minimum"]):
        assert frame.sites.nunique() == frame.launches.nunique() == 1
        s = frame.set_index("name").macro_rmse_mm
        assert len(s) == len(PANEL) and set(s.index) == set(PANEL)
        sub = ci[ci["sample"].eq(sample) & ci.minimum.eq(minimum)].set_index("name")
        assert (sub.valid_draws == 4096).all()
        for name, rec in sub.iterrows():
            terms = name.split("-")
            val = s[terms[0]] if len(terms) == 1 else s[terms[0]] - s[terms[1]]
            assert abs(rec.estimate - val) < 1e-9


def test_site_table_recovers_every_support_threshold():
    site = pd.read_csv(BASE / "sounding_site_rmse.csv")
    summary = pd.read_csv(BASE / "sounding_metrics.csv")
    assert len(site) == site.station.nunique() == 19
    for row in summary[summary["sample"].eq("all")].itertuples():
        selected = site[site.launches >= row.minimum]
        assert row.launches == selected.launches.sum() and row.sites == len(selected)
        assert abs(row.macro_rmse_mm - selected[row.name].mean()) < 1e-9
