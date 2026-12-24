"""Forecast invariants in simulations and archived development years."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from align import fill
from daily import HERE, OUT, stations
from filters import eval_subset
from innovation import aligned_cycle, histories
from products import FIRST
from season import annual
from separation import climatology
from spec import MAIN, Case
from state import calendar, get, source, state
from test_horizon import example


def test_cycle_alignment():
    x = np.arange(5)
    assert annual(x, 0).shape == (5, 1)
    assert (annual(x, 0) == 1).all()
    r, _, _, a, _ = example()
    b, m = fill(a, r, 0)
    seen = np.isfinite(a)
    assert np.isfinite(b).all() and m[seen].all()
    np.testing.assert_equal(b[seen], a[seen])
    a[:] = np.nan
    b, m = fill(a, r, 1)
    assert not m.any() and not b.any()


def test_causal_innovation():
    r, q, t, z, h = example()
    count = 8
    o = np.arange(t, t + count)

    def build(z, h):
        f = state(z, h, r, q, o, t)
        c, b = aligned_cycle(f, z, r, q)
        x = histories(f, z, r, q, b)
        y = state(z, h, r, q, o, t, displacement=365)
        return c, x, y["bank"], y["tail"]

    orig = build(z, h)
    z[t + 3 :] = 630
    h[t + 3 :] = 130
    alternative = build(z, h)
    for i, (a, b) in enumerate(zip(orig, alternative)):
        if i == 1:
            assert not np.allclose(a, b)
            np.testing.assert_allclose(a[:3], b[:3], atol=1e-6)
        else:
            np.testing.assert_array_equal(a, b)
    with pytest.raises(AssertionError):
        state(z, h, r, q, o, t, displacement=-1)


def test_history_orientation():
    from bridge import schedule, hour

    t = schedule("sonde")
    assert len(t) == 35070 and (np.diff(t) == 1).all()
    assert t[0] + 6 == hour("2022-01-01")
    assert t[-1] + 1 == hour("2026-01-01")
    g = schedule("sealed")
    assert len(g) == 1101 and (g % 24 == 23).all()
    assert g[0] + 1 == hour("2022-01-02")
    assert g[-1] + 90 * 24 == hour("2025-12-31T23")
    assert Case("original", 2022).full and not Case("original", 2025).full
    assert len(Case("local", 2019).query()) == 10
    assert len(Case("balloon", 2023).query()) == 19
    assert set(Case("additional", 2024).query().station).isdisjoint(
        stations("train").station
    )


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or not (OUT / "adaptive/today_48_73_10000.pt").exists(),
    reason="Torch and local ensemble required",
)
def test_forecast_replay():
    import torch
    from forecast import Model, setup
    from bank import readgeo
    from compare import assess

    torch.set_num_threads(2)
    m = Model()
    r, z, h = source("cas", FIRST, 2017)
    q = readgeo(stations("dev").iloc[::11].reset_index(drop=True), "dev")
    o = calendar(2017)
    f = setup(z, h, r, q, o, True)
    truth = eval_subset(get(2017, FIRST), 11)
    g = dict(m.results(f, z, h, r, q, MAIN, 2017))
    assert len(g) == len(MAIN) and set(g) == set(MAIN)
    assert all(
        v.shape == (275, len(q), 90) and np.isfinite(v).all() and v.min() >= 0
        for v in g.values()
    )
    np.testing.assert_array_equal(g["split"], m.core(f))
    np.testing.assert_array_equal(g["season"], g["fixed"])
    np.testing.assert_allclose(
        g["split"][:, :, :3], g["fast_only"][:, :, :3], atol=1e-5
    )
    np.testing.assert_allclose(
        g["slow_only"][:, :, :3], g["season"][:, :, :3], atol=1e-5
    )
    np.testing.assert_allclose(g["split"][:, :, 7:], g["linear"][:, :, 7:], atol=1e-5)
    for n in (0, 133, 274):
        f0 = state(z[: o[n] + 1], h[: o[n] + 1], r, q, o[n : n + 1], o[0])
        f0.update(climatology(f0, z[: o[0]], r, q))
        np.testing.assert_allclose(
            m.core(f0)[0], g["split"][n], atol=0.00015, rtol=1e-5
        )
    for k in ("season", "split", "innovation", "ridge", "daily", "prior_year"):
        print(
            k,
            {
                j: round(v, 4)
                for j, v in assess(truth, g[k]).items()
                if j in ["D1", "D2-7", "D30", "D90", "D1-30", "D1-90", "D31-90"]
            },
        )


@pytest.mark.skipif(
    not (HERE / "zenodo_summary.json").exists(), reason="source comparison not run"
)
def test_public_profile_overlap():
    d = pd.read_csv(HERE / "zenodo_station_check.csv")
    assert d.n_common.sum() == 34307 and d.n_local.sum() == 34434
    assert d.n_equal_zwd.sum() == d.n_common.sum() == d.n_equal_all.sum()
    assert d.zwd_max_abs.max() < 1.0e-6
