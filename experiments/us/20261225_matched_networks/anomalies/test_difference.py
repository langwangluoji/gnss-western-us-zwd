"""Algebra, leap matching, zero-signal and common-support checks."""

import numpy as np
import pandas as pd
import pytest
from difference import (
    LAGS,
    MEASURES,
    analyze,
    average,
    match_lag,
    matched,
    monthdays,
    pool,
)


def toy(year, n=4):
    a = monthdays(year)
    nn = len(a)
    s = np.arange(n)
    m = np.random.default_rng(year)
    # Fixed site-date pattern and an arbitrary annual offset.
    v = 0.04 * a[:, 1:][:, None, :] + s[None, :, None]
    off = (1 + (year % 5)) * (1 + s[None, :, None])
    early = v.copy()
    early[..., 7:] = 0.0
    z = dict(
        year=year,
        names=s,
        days=np.full(n, 300),
        season=v,
        obs=v + off,
        persistence=v + 5,
        short=v + early,
        split=v + off,
        gru=v + m.normal(size=v.shape),
    )
    return z


@pytest.mark.parametrize(
    "a,b", [(2017, 2018), (2019, 2020), (2020, 2021), (2020, 2024)]
)
def test_match(a, b):
    i, j = matched(a, b)
    u, v = monthdays(a), monthdays(b)
    for lag in LAGS[1:]:
        x, y = match_lag(i, j, lag)
        assert ((i[y] - i[x]) == lag).all() and ((j[y] - j[x]) == lag).all()
        assert np.array_equal(u[i[y]], v[j[y]])
    if b == 2020 or b == 2021:
        assert len(i) == 216 and np.all(u[i, 0] >= 301)
    else:
        assert i[0] == j[0] == 0


def test_cancellation():
    a, b = toy(2019), toy(2020)
    z = analyze(a, b)
    assert len(z) == 4 * 8 * 5 * 2
    np.testing.assert_allclose(z.loc[z.lag > 0, "target_sq"], 0, atol=1e-20)
    np.testing.assert_allclose(z.loc[z.model == "split", "model_sq"], 0, atol=1e-20)
    np.testing.assert_allclose(
        z.loc[z.model == "short", "displacement_sq"], 0, atol=1e-20
    )
    assert z.loc[(z.lag == 0) & (z.model == "split"), "gain_sq"].min() > 0


def test_explicit_observations_and_roots():
    a, b = toy(2017, 3), toy(2018, 3)
    a["obs"][::2, 0, 1:5] = np.nan
    b["obs"][3::4, 0, 5:11] = np.nan
    b["days"][2] = 179
    a["short"][:, :, :7] += 2.0
    a["short"][::3, 1, :7] += 7
    a["obs"][:, :, :7] += 2.0
    z = analyze(a, b)
    t = z.query(
        "endpoint=='D1-30' and lag==90 and model=='short' and support=='standard'"
    ).iloc[0]
    errors = []
    for s in range(2):
        er = []
        for i in range(len(a["obs"]) - 90):
            terms = [
                k
                for k in range(30)
                if all(
                    np.isfinite(f["obs"][j, s, k]) for f in (a, b) for j in (i, i + 90)
                )
            ]
            if len(terms) < 24:
                continue
            means = []
            for name in ("obs", "season", "short"):
                means.append(
                    np.mean(
                        [
                            (
                                a[name][i + 90, s, k]
                                - b[name][i + 90, s, k]
                                - a[name][i, s, k]
                                + b[name][i, s, k]
                            )
                            / 2
                            for k in terms
                        ]
                    )
                )
            y, c, d = means
            er.append(((y - c) ** 2, (y - d) ** 2))
        errors.append(er)
    roots = np.array([np.sqrt(np.mean(e, axis=0)) for e in errors])
    assert t.cases == sum(map(len, errors)) and t.sites == 2
    np.testing.assert_allclose(
        t.gain_rms, (roots[:, 0] - roots[:, 1]).mean(), atol=1e-10
    )
    np.testing.assert_allclose(t.gain_sq, t["first"] + t["next"] + t.late, atol=1e-10)
    assert t.gain_rms < 0 and t.late == 0


def test_missing_panel_is_visible():
    a, b = toy(2017, 1), toy(2019, 1)
    z = analyze(a, b).assign(study="x", region="west")
    f = z.assign(study="j", region="west", sites=0, cases=0)
    f[MEASURES] = np.nan
    d = pool(pd.concat([z, f]), 2)
    assert d.nonempty.eq(1).all() and d.season_sq.isna().all()
    r = average(d)
    assert r.pairs.eq(0).all()
    assert r.vs_zero.isna().all()


def test_identical_post_week_strided_layout():
    a, b = toy(2017), toy(2021)
    for year in (a, b):
        z = year["gru"]
        year["season"] = np.ascontiguousarray(z.transpose(0, 2, 1)).transpose(0, 2, 1)
        year["short"] = z.copy(order="C")
        year["short"][:, :, :7] += 1.0
        assert year["short"].strides != year["season"].strides
    d = analyze(a, b)
    q = d[(d.model == "short") & d.endpoint.isin(["D30", "D8-30", "D90", "D31-90"])]
    assert len(q) == 32 and q.gain_rms.eq(0).all() and q.displacement_sq.eq(0).all()
