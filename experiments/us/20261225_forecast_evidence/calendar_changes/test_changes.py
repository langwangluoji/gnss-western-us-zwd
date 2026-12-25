from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "20261225_matched_networks" / "anomalies"))
from change_terms import (
    band,
    changes,
    derive,
    eligibility,
    explain,
    levels,
    make_calendar,
    masks,
    month_lookup,
)


def fixture(year=2018, offset=3.0, d=2.0):
    n = 3
    v = np.arange(364)[:, None].astype(float) + np.array([40.0, 50.0, 80.0])
    season = month_lookup(v, year).copy() + offset
    z = season.copy()
    z[..., :7] += d
    p, logs = derive(dict(season=season, short=z, week_west=z), v, year)
    values = dict(
        **p,
        obs=z + 4,
        days=np.ones(n) * 300,
        names=np.array(["A", "B", "C"]),
        year=year,
    )
    return values, logs


def test_calendar():
    rng = np.random.default_rng(606)
    daily = rng.uniform(10, 100, (364, 3))
    y = month_lookup(daily, 2017)
    assert np.array_equal(make_calendar(y), daily)
    t = month_lookup(daily, 2020)
    assert t.shape == (276, 3, 90)
    ds = pd.date_range("2020-01-02", "2020-12-31")
    look = dict(zip(pd.date_range("2017-01-02", "2017-12-31").strftime("%m-%d"), daily))
    look["02-29"] = (look["02-28"] + look["03-01"]) / 2
    aligned = np.stack([look[k] for k in ds.strftime("%m-%d")])
    np.testing.assert_array_equal(np.vstack([t[:, :, 0], t[-1, :, 1:].T]), aligned)
    messed = y.copy()
    messed[174, 1, 5] += 0.01
    with pytest.raises(AssertionError):
        make_calendar(messed)


def test_identity():
    t = np.random.default_rng(17).normal(size=(4, 44, 3))
    mask = np.ones((44, 3), dtype=bool)
    mask[:13, 0] = False
    mask[:15, 1] = False
    n, mean, root = eligibility(mask)
    assert n == dict(sites=2, cases=75)
    y, c, a, f = t
    m = explain(y, c, a, f, a, c + a, mean, root)

    def bruteforce(e):
        return sum(np.mean(e[mask[:, s], s] ** 2) for s in [0, 2]) / 2

    assert m["full_gain"] == pytest.approx(bruteforce(y) - bruteforce(y - a - c))
    assert m["correction_term"] == pytest.approx(bruteforce(y) - bruteforce(y - a))
    assert m["interaction"] == pytest.approx(-2 * mean(c * a))


def test_support():
    valid = np.zeros((1, 2, 90), dtype=bool)
    valid[0, 0, 6:30] = True
    valid[0, 1, 7:30] = True
    n, u, v = band(valid, {"obs": valid.astype(float)}, 1, 30)
    q = dict(masks(n, 1, 30))
    assert np.array_equal(q["standard"], [[True, False]]) and not q["complete"].any()
    assert u["obs"][0, 0] == 1
    assert v[0, 0] == pytest.approx(1 / 24) and v[0, 1] == 0


def test_clipping_and_coincident_reference():
    t, _ = fixture(2017, 0, 1)
    a, b = fixture(2018, 55, -45)
    assert sum(v["negative"] for v in b) > 0 and a["short_rebase"].min() == 0
    for col in ["short_rebase", "short_replace"]:
        np.testing.assert_array_equal(t[col], t["short"])
    x = levels(
        {k: a[k] for k in ["fixed", "season", "short_rebase"]},
        a["season"],
        a["days"],
        2018,
    )
    score = pd.DataFrame(x)
    assert score.loc[score.model == "season", "rmse"].max() == 0


def test_matched_transformation_and_terms():
    a, _ = fixture(2017, 0, 1.0)
    b, _ = fixture(2020, 10, 5.0)
    s = pd.DataFrame(changes(a, b))
    assert len(s) == 2 * 2 * 8 * 2 and s.sites.eq(3).all()
    u = s.query("lag==0 and endpoint=='D1-30'")
    # Seasonal change of -10 and seven changes of -4, scaled by sqrt(2).
    assert np.allclose(u.model_sq, 0)
    assert np.allclose(u.season_sq, (7 * 4 / 30) ** 2 / 2)
    assert np.allclose(u.change_sq, 50)
    assert np.allclose(u.interaction, -10 * 7 * 4 / 30)
    assert np.allclose(u.full_gain, u.target_sq)
    assert s.query("lag==90").model_sq.max() < 1e-12
    assert s.query("lag==90").target_sq.max() < 1e-12
    b["names"][0] = "D"
    with pytest.raises(AssertionError):
        changes(a, b)
