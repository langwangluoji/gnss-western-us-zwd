"""End-to-end checks from synthetic outcomes. No verification product is read."""

import numpy as np

from archive_design import YEARS, DOMAINS
from calendar_inputs import geometry
from annual_surface import CALENDARS
from issue_set import Trial, METHODS
from verification import Panel, ENDPOINTS
from score_calendar import Evaluation, processing, summarize_periods
from paired_calendar import TESTS, make_primary, sample, other_tests, daily_tests
from regional_law import LAWS, WINDOWS
from score_uncertainty import calculate, metrics
from contributions import corrections, phases, within_dates, subset, METHODS as DIAG
from verification import statistics
from season import xy
from scipy.spatial.distance import cdist
from compare import windows
from probability import GRID
from scipy.special import ndtri


def synthetic(reg="iberia", y=2020):
    c = Trial(reg, y)
    r = geometry(reg, "reference")
    q = c.query().iloc[:10].reset_index(drop=True)

    class Subset:
        def query(self):
            return q

    case = Subset()
    for k in ["orig", "name", "soundings", "key", "path", "region", "year"]:
        setattr(case, k, getattr(c, k))
    n = len(c.orig)
    m = len(q)
    rng = np.random.default_rng(70 + y)
    mu = (
        100.0
        + 25.0 * np.cos(np.arange(n + 90)[:, None] / 50.0)
        + rng.normal(0, 1, (n + 90, m))
    )
    truth = mu + rng.normal(0.0, 13.0, mu.shape)
    truth[14:180, 1] = np.nan
    truth[30:235, 2] = np.nan
    truth[65, 5] = np.nan
    info = dict(
        origins=c.orig,
        names=q.station.values,
        scale=np.full_like(mu, 15.0),
        eligible_km=cdist(xy(q), xy(r)).min(1),
        fields=np.array(["rough"]),
        geo=q.rough.to_numpy()[:, None],
        refs=r.station.values,
    )
    out = Evaluation.__new__(Evaluation)
    Panel.__init__(out, case, synthetic=(info, dict(variants=METHODS), truth))

    def pred(k):
        assert k in METHODS
        if k == "season":
            return windows(mu + 3.0)
        if k == "calendar":
            return windows(mu)
        if k == "dynamic":
            ans = windows(mu).copy()
            ans[..., :7] += 2.0
            ans[..., 7:30] += 1.0
            ans[..., 30:] += 0.5
            return ans
        return windows(mu + (METHODS.index(k) % 4) * 0.75)

    out.pred = pred
    return out


def test_tabulation_includes_each_method():
    import pandas as pd

    p = synthetic()
    values, counts = processing(p)
    assert p.m == 10 and counts["sites180"] == 9
    assert len(values[0]) == len(ENDPOINTS) * 3 * len(METHODS)
    assert len(values[1]) == 13 * len(METHODS) and len(values[2]) == 90 * len(METHODS)
    a = values[0]
    g = a[
        (a.endpoint == "D31-90") & (a["mode"] == "standard") & (a.model == "calendar")
    ]
    test = pd.concat(
        [g.assign(panel=r, year=y) for r in DOMAINS for y in YEARS], ignore_index=True
    )
    result = summarize_periods(test, ["endpoint"])
    assert (result.panel == "equal").sum() == 1
    np.testing.assert_allclose(result.rmse, g.rmse.iloc[0])
    assert "calendar" not in CALENDARS


def test_pairs_and_signs():
    p = synthetic()
    z, d = sample(p, TESTS, "cpu", 90, reps=40)
    assert d.shape == (40, 2)
    assert z[0] > 0 and z[1] < 0
    rng = np.random.default_rng(3)
    obs = np.broadcast_to(z, (4, 9, 2)) + rng.normal(0, 0.01, (4, 9, 2))
    within = obs[:, :, None, :] + rng.normal(0, 0.01, (4, 9, 40, 2))
    a = make_primary(obs, within, 90)
    b = a[(a.family == "primary") & (a["mode"] == "combined")]
    np.testing.assert_allclose(b.gain, obs.mean((0, 1)))
    assert b.regions_positive.to_list() == [4, 0]
    assert set(k for a, b, _ in other_tests() + daily_tests() for k in (a, b)) <= set(
        METHODS
    )


def test_temporal_attribution_and_groups():
    p, q = synthetic(), synthetic(y=2019)
    d = corrections(p)
    for row in d:
        assert np.isclose(
            row["calendar"] + row["week"] + row["remainder"] + row["late"], row["total"]
        )
    v = [{k: u.band(u.pred(k)) for k in DIAG} for u in [p, q]]
    assert len(phases(p, v[0], "D31-90")) == 60
    score = {k: statistics(f, p.yband, p.keep())[..., 1] for k, f in v[0].items()}
    g = subset(p, score)
    assert len(g) > 0
    grouped = within_dates([p, q], v)
    assert len(grouped) > 0
    # The artificial time-invariant offsets disappear on matched calendar dates.
    assert max(abs(r["reduction"]) for r in grouped) < 1.0e-8


def test_regional_probabilities_and_crps():
    p = synthetic()
    simple = np.tile(ndtri(GRID), (len(WINDOWS), 1))
    grids = {k: (simple if k != "strata" else np.tile(simple, (4, 1, 1))) for k in LAWS}
    records, point, draw = calculate(p, grids, reps=9)
    assert len(records) == len(WINDOWS) * len(LAWS)
    assert np.max(np.abs(draw)) < 1.0e-12 and np.max(np.abs(point)) < 1.0e-12
    y, mu, sd = np.array([20.0, 50.0]), np.array([18.0, 20.0]), np.array([11.0, 16.0])
    v = metrics(y, mu, sd, ndtri(GRID))
    samples = np.maximum(0.0, mu[:, None] + sd[:, None] * ndtri(GRID))
    direct = np.mean(np.abs(samples - y[:, None]), 1) - 0.5 * np.mean(
        np.abs(samples[:, :, None] - samples[:, None, :]), axis=(1, 2)
    )
    np.testing.assert_allclose(direct, v[:, 0], atol=1.0e-10)
