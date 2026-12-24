"""Synthetic leakage tests plus optional end-to-end replay checks on development data."""

import gzip

import numpy as np
import pandas as pd
import pytest
from analogue import controls
from bank import kernels, readgeo
from compare import aggregate, assess, macro, windows
from daily import (
    DATA,
    HERE,
    LAYOUTS,
    OUT,
    RECENT,
    recent_means,
    stations,
    timeidx,
    validate_hourly,
)
from filters import BINS, components, direct, pooled, prediction, vector
from products import FIRST, read_ngl_file, xyz
from slow import candidates, contrast, read, term
from state import calendar, get, source, state


def example():
    r = readgeo(
        stations("train").iloc[LAYOUTS[FIRST][:25]].reset_index(drop=True), "train"
    )
    q = readgeo(stations("dev").iloc[:7].copy(), "dev")
    t = timeidx("2007-01-01")
    rs = np.random.default_rng(20261224)
    a = np.arange(t + 120)[:, None]
    z = 90 + 20 * np.sin(a / 365 * 2 * np.pi) + rs.normal(0, 12, (t + 120, len(r)))
    z[::17, ::3] = np.nan
    tail = z[:, :, None] + rs.normal(0, 4, (*z.shape, 4))
    return r, q, t, z, tail


def test_metadata():
    train, dev, test = [stations(k) for k in ("train", "dev", "test")]
    assert (len(train), len(dev), len(test)) == (1028, 223, 222)
    assert len(set(test.physical_group)) == 218
    a, b, c = (set(f.physical_group) for f in [train, dev, test])
    assert not ((a & b) | (a & c) | (b & c))
    for v in LAYOUTS.values():
        assert len(v) == 182
        assert not (set(train.iloc[v].station) & set(test.station))
    additional = pd.read_csv(HERE / "spatial_sites.csv")
    assert (additional.nearest_old_km > 5).all()
    assert len(additional) == 100 and additional.station.is_unique
    assert not set(additional.station) & (
        set(train.station) | set(dev.station) | set(test.station)
    )


def test_calendar_and_invalid_days():
    assert len(calendar(2024)) == 276 and len(calendar(2023)) == 275
    assert calendar(2024)[-1] + 90 == timeidx("2024-12-31")
    assert calendar(2024, True)[-1] == timeidx("2024-12-31")
    assert BINS.sum() == 365
    a = np.arange(185.0)[:, None]
    assert windows(a).shape == (95, 1, 90)
    assert windows(a)[3, 0, 0] == 4 and windows(a)[3, 0, -1] == 93
    pred = windows(a) * 2
    obs = windows(a).copy()
    obs[0, 0, :6] = np.nan
    obs[1, 0, :7] = np.nan
    y, p = aggregate(obs, pred, 1, 30)
    assert y[0, 0] == 18.5 and p[0, 0] == 37
    assert np.isnan(y[1, 0]) and np.isnan(p[1, 0])
    assert np.isclose(macro(np.array([[1, 3], [1, np.nan]])), 2)


def test_state_is_causal_and_consistent():
    r, q, t, z, h = example()
    o = np.arange(t, t + 51)
    f = state(z, h, r, q, o, t, extras=True)
    reference = dict(controls(f, z, r, q))
    for j in [0, 29, 50]:
        end = t + j + 1
        zz = z.copy()
        hh = h.copy()
        zz[end:] = 675
        hh[end:] = 420
        g = state(zz, hh, r, q, o, t, extras=True)
        s = state(z[:end], h[:end], r, q, o[j : j + 1], t, extras=True)
        for k in ("bank", "tail", "aux", "density", "mu", "scale", "lastyear"):
            expected = f[k][j : j + 1]
            np.testing.assert_allclose(expected, g[k][j : j + 1], rtol=1e-5, atol=2e-5)
            np.testing.assert_allclose(expected, s[k][:1], rtol=1e-5, atol=2e-5)
        assert np.array_equal(zz[:end], z[:end], equal_nan=True)
        for target, pp in controls(s, z[:end], r, q):
            np.testing.assert_allclose(
                reference[target][j], pp[0], rtol=2e-5, atol=1.0e-4
            )
    with pytest.raises(AssertionError):
        state(z, h, r, r.iloc[:1], o, t)
    with pytest.raises(AssertionError):
        state(z, h, r, q, o, t + 1)


def test_absent_reference_day_and_height_weights():
    r, q, t, z, h = example()
    z[t] = np.nan
    h[t] = np.nan
    f = state(z, h, r, q, np.array([t]), t)
    assert f["ref_count"][0] == 0
    assert (f["bank"][:, :, 0] == 0).all()
    assert (f["tail"] == 0).all()
    w, _ = kernels(q, r)
    np.testing.assert_allclose(w.sum(-1), 1, rtol=1e-6)


def test_recent_hours():
    h = np.arange(24, dtype=float)
    np.testing.assert_allclose(recent_means(h), [23, 22, 20.5, 17.5])
    h[-2:] = np.nan
    np.testing.assert_allclose(
        recent_means(h), [np.nan, np.nan, 19.5, 16.5], equal_nan=True
    )
    assert RECENT == [1, 3, 6, 12]


def test_ngl_parser_calendar_and_role():
    site = b"HI01"
    pos = xyz(36.0, -115.0, 200.0)
    start = (
        b"+TROP/STA_COORDINATES\n HI01 A 0001 P "
        + b" ".join(str(x).encode() for x in pos)
        + b" IGS20_ NGL\n-TROP/STA_COORDINATES\n"
    )
    start += b"+TROP/SOLUTION\n*SITE ___EPOCH____ TROTOT _SIG TRWET TGETOT _SIG TGNTOT _SIG WVAPOR _SIG MTEMP\n"

    def make(hrs):
        return gzip.compress(
            start
            + b"".join(
                f" HI01 24:060:{i * 300:05d} 2222.2 0.1 {50 + i // 12}.0 0 0 0 0 222 0 283\n".encode()
                for i in range(hrs * 12)
            )
            + b"-TROP/SOLUTION\n"
        )

    d, info, _, hh = read_ngl_file(make(18), site, 2024, 60, pos)
    assert d == 58.5 and info[2] == 18
    assert hh[8] == 58 and np.isnan(hh[20])
    assert np.isnan(read_ngl_file(make(17), site, 2024, 60, pos)[0])
    assert np.isnan(read_ngl_file(make(24), site, 2024, 60, pos + 101.0)[0])
    with pytest.raises(ValueError):
        read_ngl_file(make(24), site, 2024, 61, pos)


@pytest.mark.skipif(not (OUT / "train.npz").exists(), reason="local CAS data")
def test_hourly_equivalence():
    for role in ("train", "dev"):
        src = DATA / (role + ".npy")
        if not src.exists():
            pytest.skip("no prior hourly package")
        with np.load(OUT / (role + ".npz")) as d:
            validate_hourly(src, d["ids"], d["z"], d["count"])


@pytest.mark.skipif(
    not (OUT / "contrast/2016.npz").exists(), reason="local fitted statistics"
)
def test_development_replay():
    yr, key = 2018, FIRST
    f = get(yr, key)
    r, z, h = source("cas", key, yr)
    q = readgeo(stations("dev"), "dev")
    o = calendar(yr)
    u = state(z, h, r, q, o, o[0], extras=True)
    for k in ("mu", "scale", "bank", "tail", "density", "aux", "lastyear"):
        np.testing.assert_allclose(f[k], u[k], rtol=1.0e-5, atol=0.0002)
    x = vector(components(u))
    p = prediction(u, x, direct(pooled(), end=4))
    a = assess(f, p)
    b = (
        pd.read_csv(HERE / "filter_dev.csv")
        .query("year==@yr and layout==@key and name=='hour_week'")
        .iloc[0]
    )
    for k in a:
        assert abs(a[k] - b[k]) < 2.0e-5
    slow = term(contrast(u), candidates(read(range(2006, 2017)))["quarter_diff"])
    assert np.isfinite(slow).all() and slow.shape == p.shape


@pytest.mark.skipif(
    not (OUT / "soundings/truncated.csv").exists(), reason="local radiosondes"
)
def test_local_evidence():
    d = pd.read_csv(OUT / "soundings/truncated.csv")
    assert len(d) == 34434 and (d.qc == "pass").sum() == 32291
    assert d.gt10.sum() == 30 and d.query("gt10 and missing").shape[0] == 21
    assert not d[["station", "nominal"]].duplicated().any()
