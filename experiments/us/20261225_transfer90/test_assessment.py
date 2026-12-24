"""Test aggregation and resampling on constructed forecasts, without opening labels."""

import numpy as np

from verification import Panel, statistics, ENDPOINTS
from spec import BANDS
from casework import Frame
from intervals import blocks
from transfer_ci import sample
from transfer_scores import weekly
from weather_diagnostics import decompose
from audit_neighbours import weekly as short_means


class Example(Panel):
    def __init__(self, c, x, values):
        self.values = values
        meta = {"names": np.arange(x.shape[1]), "origins": c.orig}
        super().__init__(c, synthetic=(meta, {"variants": list(values)}, x))

    def pred(self, k):
        return self.values[k]


def synthetic():
    c = Frame("west", "target", 2018)
    rng = np.random.default_rng(32)
    n, m = len(c.orig), 9
    x = rng.normal(80, 5, (n + 90, m))
    z = rng.normal(0, 2, (n, m, 90))
    x[1::9, 3] = np.nan
    x[:200, 5] = np.nan
    arrays = {"a": 80.0 + z, "b": 80.0 + z * 0.5, "c": 80.0 + np.zeros_like(z)}
    return Example(c, x, arrays)


def test_paired_draws_use_same_station_dates():
    p = synthetic()
    contrast = [("a", "b", "D1-30"), ("a", "a", "D1-30"), ("b", "a", "D31-90")]
    obs, sims = sample(p, contrast, "cpu", 90, False, 41)
    assert sims.shape == (41, 3)
    assert obs[1] == 0 and (sims[:, 1] == 0).all()
    w = blocks(2018, p.n, 90, 41)
    for j, (a, b, k) in enumerate(contrast):
        idx = ENDPOINTS.index(k)
        ok = p.keep()[..., idx]

        def metric(tag, weights):
            sq = (p.band(p.pred(tag))[..., idx] - p.yband[..., idx]) ** 2
            m = ok * weights[:, None]
            return np.sqrt(
                (sq * m).sum(0)[m.sum(0) > 0] / m.sum(0)[m.sum(0) > 0]
            ).mean()

        for i, weights in enumerate([np.ones(p.n), w[0], w[11]]):
            target = obs[j] if i == 0 else sims[[0, 11][i - 1], j]
            np.testing.assert_allclose(
                metric(a, weights) - metric(b, weights),
                target,
                rtol=1.0e-9,
                atol=1.0e-10,
            )


def test_short_support_and_annual_exclusion():
    p = synthetic()
    v = p.pred("a")
    z = short_means(p, v[..., :7])
    np.testing.assert_allclose(z, p.band(v)[..., :3], atol=1.0e-10)
    w = weekly(p, v)
    assert len(w) == 13 and w.iloc[-1].start == 85
    st = statistics(p.band(v), p.yband, p.keep())
    np.testing.assert_allclose(w.iloc[0].rmse, np.nanmean(st[:, 2, 1]))
    assert w.iloc[0].sites == 8


def test_calendar_and_temporal_attribution_sum_exactly():
    p = synthetic()
    idx = ENDPOINTS.index("D1-90")
    keep = p.keep()[..., idx]
    vals = decompose(p.yday, p.pred("a"), p.pred("b"), p.pred("c"), keep, 1, 90)
    assert vals["other"]["stations"] == 8
    np.testing.assert_allclose(
        2 * vals["terms"]["calendar"], vals["other"]["total"], atol=1.0e-8
    )
    for k in ("D1-30", "D31-90", "D1", "D8-30"):
        x = decompose(
            p.yday,
            p.pred("a"),
            p.pred("a"),
            p.pred("b"),
            p.keep()[..., ENDPOINTS.index(k)],
            *BANDS[k],
        )
        assert x["terms"]["calendar"] == 0.0
        if k == "D31-90":
            assert x["terms"]["week"] == x["terms"]["remainder"] == 0.0
        if k == "D1":
            assert x["terms"]["late"] == x["terms"]["remainder"] == 0.0
