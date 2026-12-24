"""Verify instrument parsers on earlier records and arithmetic with constructed outcomes."""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
import verify_issue as v


def test_first_utc_date_is_not_the_observation_end(monkeypatch):
    import datetime as dt

    monkeypatch.setattr(
        v, "stamp", lambda: dt.datetime(2027, 3, 24, 23, 59, tzinfo=dt.timezone.utc)
    )
    with pytest.raises(RuntimeError):
        v.check_date()
    monkeypatch.setattr(
        v, "stamp", lambda: dt.datetime(2027, 3, 25, tzinfo=dt.timezone.utc)
    )
    v.check_date()


def test_two_sets_of_issued_values_and_common_partial_days():
    if not v.ADJUSTED.exists():
        pytest.skip("Detailed dated forecast snapshots are local")
    d, t = v.issued()
    sites = d[d.lead == 1]
    assert sites.station.is_unique and len(sites) == 341
    assert len(list(v.archives(sites, v.ROOT))) == 663
    zeros = d.pivot(index="valid_day", columns="station", values="split")
    obs = pd.DataFrame(
        35.0, index=pd.date_range("2026-01-01", v.LAST_VALID), columns=zeros.columns
    )
    obs.loc[v.DATES, :] = zeros.values
    # A day missing from a week leaves six matching days. Two do not qualify.
    subset = sites.loc[sites.panel == "original", "station"].tolist()
    obs.loc[v.DATES[0], subset[0]] = np.nan
    obs.loc[v.DATES[:2], subset[1]] = np.nan
    obs.loc[:"2026-12-20", subset[2]] = np.nan
    out = pd.DataFrame(v.evaluate(d, t, obs))
    assert len(out) == len(v.ENDPOINTS) * 3 * 4 * 2
    assert out.loc[out.method == "split", "rmse"].eq(0).all()
    w = out[(out.panel == "original") & (out.endpoint == "week1")]
    assert w.loc[w["mode"] == "annual", "sites"].eq(220).all()
    assert w.loc[w["mode"] == "available", "sites"].eq(221).all()
    assert w.loc[w["mode"] == "annual", "complete"].eq(219).all()
    assert w.loc[w.method == "season", "age_cover90"].notna().all()
    assert w.loc[w.method == "split", "split_cover90"].isna().all()


def test_historical_instruments():
    import soundings
    from daily import OUT
    from products import destinations

    sites = pd.read_csv(v.FIRST_STUDY / "sonde_sites.csv")
    paired = OUT / "soundings/igra_daily.csv"
    if not paired.exists():
        pytest.skip("Historical target archives are local")
    old = pd.read_csv(paired, parse_dates=["date"])
    for i in [0, 6, 18]:
        s = sites.iloc[i]
        y = v.launches(
            soundings.archive(s.station), s, 2024, pd.Timestamp("2026-01-01")
        )
        z = (
            old[
                (old.station == s.station)
                & (old["case"] == "pair")
                & old.date.dt.year.between(2024, 2025)
            ]
            .set_index("date")
            .z
        )
        y = y[y.index.year.isin([2024, 2025])]
        np.testing.assert_array_equal(y.index, z.index)
        np.testing.assert_allclose(y, z, atol=1e-9, rtol=0.0)
    p = OUT / "ngl/sealed/AGMT.2024.trop.zip"
    with np.load(destinations("sealed")[0]) as src:
        j = src["names"].tolist().index("AGMT")
        from daily import timeidx

        k = timeidx("2024-01-01") - int(src["start"])
        expect = src["z"][k : k + 366, j]
    tab = pd.read_csv(v.FIRST_STUDY / "station_geometry.csv").set_index("station")
    site = SimpleNamespace(
        lat=tab.loc["AGMT", "lat"],
        lon=tab.loc["AGMT", "lon"],
        height_m=tab.loc["AGMT", "height"],
    )
    args = dict(
        station="AGMT",
        year=2024,
        file=p.name,
        panel="original",
        sha256=v.sha(p),
        status=200,
    )
    actual, _ = v.parse((args, p.parent, site))
    np.testing.assert_equal(actual.to_numpy(), expect)
