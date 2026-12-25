"""Exercise the two scoring paths with synthetic labels only."""

import numpy as np
import pandas as pd

from domain import utc
from velocity_age import SCENARIOS, FAMILY
from velocity_age_scores import spatial, balloon_member
from wind_scores import Resample


def test_station_and_horizon_weighting():
    r = np.random.default_rng(394)
    ts = utc("2025-01-01") + np.arange(544) * 6
    pos = r.normal(size=(19, 2))
    y = r.normal(90, 14, size=(len(ts), len(pos), 7))
    y[r.uniform(size=y.shape) < 0.12] = np.nan
    y[:450, 1, 2] = np.nan
    y[:500, 10, 6] = np.nan
    packets = []
    for seed in [17, 42]:
        pack = {"ts": ts}
        for k in SCENARIOS:
            pack[k] = r.normal(90, 17, size=y.shape)
        packets.append((seed, pack))
    tab, detail = spatial(ts, pos, y, packets, 120, draws=155)
    assert len(tab[tab.sim_lo.notna()]) == 4
    assert set(tab[tab.sim_lo.notna()].name) == set(FAMILY)
    for s, packet in packets:
        h = detail[detail.seed == s].set_index("name")
        for tag in SCENARIOS:
            sq = (packet[tag] - y) ** 2
            score = np.sqrt(np.nanmean(sq, axis=0))
            score[np.isfinite(y).sum(0) < 120] = np.nan
            expected = np.nanmean(score, axis=0)
            np.testing.assert_allclose(
                h.loc[tag, ["now", "h1", "h2", "h3", "h4", "h5", "h6"]].values, expected
            )
            np.testing.assert_allclose(h.loc[tag, "future"], expected[1:].mean())
    np.testing.assert_allclose(
        tab[tab.name == "total"].estimate,
        tab[tab.name == "direction"].estimate.to_numpy()
        + tab[tab.name == "speed"].estimate.to_numpy(),
    )


def test_wind_indexing_and_centred_increments():
    r = np.random.default_rng(816)
    ts = utc("2022-01-01") + np.arange(146) * 24
    sites = np.array(["alpha", "beta", "delta", "gamma"])
    loc = pd.MultiIndex.from_product([ts, sites], names=["hour", "station"]).to_frame(
        index=False
    )
    d = loc.assign(
        nominal=pd.to_datetime(loc.hour, unit="h"), integral=100.0, share=0.99
    )
    d = d.sample(frac=1.0, random_state=10).reset_index(drop=True)
    dim = (len(ts), len(sites))
    u = r.standard_normal(size=(*dim, 2)) * 10
    missing = r.standard_normal(size=(*dim, 2))

    def col(x):
        return np.stack([missing, x], axis=2)

    p = dict(ts=ts - 6, names=sites, C=col(u), D=col(-u))
    for j, key in enumerate(SCENARIOS):
        p[key] = np.full((*dim, 7), -1.0)
        p[key][..., 6] = 100 + j
    ix = pd.MultiIndex.from_frame(loc).get_indexer(
        pd.MultiIndex.from_frame(d[["hour", "station"]])
    )
    obs = u.reshape(-1, 2)[ix]
    result, support = balloon_member(d, obs, p, Resample(d, 2022, draws=24))
    assert support["full"] == support["wind"] == 584
    assert support["changes"] == 580 and support["hour_gap"] == {"24": 580}
    np.testing.assert_allclose(result["total"], 3)
    np.testing.assert_allclose(result["direction"], 2)
    np.testing.assert_allclose(result["speed"], 1)
    np.testing.assert_allclose(result["alignment"], 2)
    np.testing.assert_allclose(result["change_alignment"], 2)
