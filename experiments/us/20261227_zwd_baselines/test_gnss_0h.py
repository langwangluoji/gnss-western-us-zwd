"""Check the issue-hour comparison using synthetic inputs and public scores only."""

import json

import numpy as np
import pandas as pd
import pytest

import gnss_0h as audit


def test_columns_time_origin_and_channels(monkeypatch):
    sites = pd.DataFrame(dict(lat=[32., 40.], lon=[-119., -114.], height=[0., 1750.]))
    ts = np.array([0, 12, 24])
    value = np.arange(6.).reshape(3, 2)

    def predict(grid, lat, lon, height, mjd):
        assert grid == audit.DEFAULT_GRID
        np.testing.assert_array_equal([lat, lon, height], sites.to_numpy().T)
        expected = np.array([[40587.], [40587.5], [40588.]]) + offset / 24.
        np.testing.assert_allclose(mjd, expected, rtol=0, atol=1e-10)
        return dict(gpt3_mm=value, saas_mm=value + 10.)

    monkeypatch.setattr(audit, "predict", predict)
    for offset, kwargs in [(.5, {}), (0., {"offset": 0.})]:
        result = audit.columns(sites, ts, **kwargs)
        np.testing.assert_array_equal(result, np.stack([value, value + 10.], axis=-1))


@pytest.fixture
def network():
    rng = np.random.default_rng(780)
    g, q = rng.random((28, 8)), rng.random((2, 8))
    q[:, 2] = [0., 1.]  # exercise both height caps
    z = rng.uniform(20., 140., (4, len(g)))
    z[[0, 2], :4] = np.nan  # exactly 24 reports, with a repeated pattern
    z[3, 8:10] = np.nan
    br = rng.uniform(20., 140., (*z.shape, 2))
    br[~np.isfinite(z)] = np.nan
    bq = rng.uniform(20., 140., (len(z), len(q), 2))
    return g, q, z, br, bq


def test_masked_residuals_against_lagrange_system(network):
    g, q, z, br, bq = network
    values, reference = audit.correction(g, q, z, br, bq)
    # Solve a separate constrained system per time and site, without grouping masks.
    for t, obs in enumerate(z):
        valid = np.flatnonzero(np.isfinite(obs))
        for j, target in enumerate(q):
            d = np.linalg.norm(g[:, :2] - target[:2], axis=1) * 1000
            ix = valid[np.argsort(d[valid])[:24]]
            xy = g[ix, :2] * 1000
            distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
            a = np.ones((25, 25))
            a[:24, :24] = np.exp(-distance / 250) + .01 * np.eye(24)
            a[-1, -1] = 0.
            w = np.linalg.solve(a, np.r_[np.exp(-d[ix] / 250), 1.])[:24]
            dh = (g[ix, 2] - target[2]) * 3000
            w *= np.exp(np.clip(dh, -2200, 2200) / 2200)
            assert reference[t, j] == pytest.approx(w @ obs[ix], abs=1e-10)
            expected = bq[t, j] + w @ (obs[ix, None] - br[t, ix])
            np.testing.assert_allclose(values[t, j], expected, rtol=0, atol=1e-10)


def test_zero_residual_retains_query_background(network):
    g, q, z, br, bq = network
    br[:] = z[..., None]
    values, _ = audit.correction(g, q, z, br, bq)
    np.testing.assert_array_equal(values, bq)


def test_constant_background_cancels_at_equal_height(network):
    g, q, z, br, bq = network
    g[:, 2] = q[:, 2] = .5
    br[:] = bq[:, :1]
    bq[:] = br[:, :1]
    values, reference = audit.correction(g, q, z, br, bq)
    for channel in (0, 1):
        np.testing.assert_allclose(values[..., channel], reference, rtol=0, atol=1e-10)


def test_inadequate_support_and_missing_background(network):
    g, q, z, br, bq = network
    z[0, 4] = np.nan
    with pytest.raises(ValueError, match="Fewer than 24"):
        audit.correction(g, q, z, br, bq)
    z[0, 4] = 50.
    br[0, 4, 1] = np.nan
    with pytest.raises(ValueError, match="Missing estimate"):
        audit.correction(g, q, z, br, bq)


def test_station_and_pooled_scores_are_averaged_after_each_fit():
    y = np.array([[10., 20., 30.], [12., np.nan, 35.]])
    use = np.array([[True, True, False], [True, False, False]])
    e = np.array([[3., 8., 999.], [-4., np.nan, 999.]])
    fits = [y + e, y - 2 * e]
    # The fits have opposite biases and a 1:2 ratio of absolute errors.
    expected = dict(rmse=1.5 * (np.sqrt(12.5) + 8) / 2,
                    mae=1.5 * (3.5 + 8) / 2,
                    bias=-.5 * (-.5 + 8) / 2,
                    pooled_rmse=1.5 * np.sqrt(89 / 3))
    assert audit.describe(y, fits, use) == pytest.approx(expected)
    with pytest.raises(ValueError, match="Empty stratum"):
        audit.describe(y, fits, np.zeros_like(use))


ORIGINAL = {"111", "kriging", "attention", "trees", "idw"}
MODELS = ORIGINAL | {"gpt3_an", "gpt3_saas", "gpt3_an_ok", "gpt3_saas_ok"}


def test_public_strata_and_original_scores():
    rows = pd.read_csv(audit.HERE / "gnss_metrics.csv", dtype={"model": str})
    assert set(rows.altitude) == {"all", "below500", "500to1500", "from1500"}
    for _, group in rows.groupby("altitude"):
        assert len(group) == len(MODELS) and set(group.model) == MODELS
        assert group.stations.nunique() == group.records.nunique() == 1
    full = rows.query("altitude == 'all'").set_index("model")
    assert (full.stations == 148).all() and (full.records == 264853).all()
    for model, part in rows.query("altitude != 'all'").groupby("model"):
        assert part.stations.sum() == 148 and part.records.sum() == 264853
        for key in ("rmse", "mae", "bias"):
            combined = np.average(part[key], weights=part.stations)
            assert combined == pytest.approx(full.at[model, key], abs=1e-9)
    old = pd.read_csv(audit.ORIGINAL / "evidence/means.csv", dtype={"model": str})
    old = old.query("region == 'all'").set_index("model")
    for model in ORIGINAL:
        assert full.at[model, "rmse"] == pytest.approx(old.at[model, "now"], abs=1e-9)


def test_public_contrasts_and_simultaneous_intervals():
    rows = pd.read_csv(audit.HERE / "gnss_metrics.csv", dtype={"model": str})
    score = rows.query("altitude == 'all'").set_index("model").rmse
    ci = pd.read_csv(audit.HERE / "gnss_intervals.csv")
    checks = json.loads((audit.HERE / "gnss_checks.json").read_text(encoding="utf-8"))
    assert checks["time_blocks"] == 48 and checks["spatial_blocks"] == 49
    assert checks["seed"] == 25122026 and checks["draws"] == 4096
    assert checks["max_kriging_discrepancy_mm"] <= 1e-9
    assert (ci.valid_draws == checks["draws"]).all()
    names = {
        "individual": MODELS,
        "descriptive": {"gpt3_an_ok-gpt3_an", "gpt3_saas_ok-gpt3_saas",
                        "gpt3_saas_ok-gpt3_an_ok"},
        "raw": {"111-gpt3_an", "111-gpt3_saas", "gpt3_saas-gpt3_an"},
        "residual": {f"{a}-{b}" for a in ("111", "kriging")
                     for b in ("gpt3_an_ok", "gpt3_saas_ok")},
    }
    assert ci.name.is_unique and set(ci.family) == set(names)
    for family, group in ci.groupby("family"):
        assert set(group.name) == names[family]
        if family in ("raw", "residual"):
            assert group.critical.nunique() == 1 and (group.critical > 0).all()
            for column, sign in [("sim_lo", -1), ("sim_hi", 1)]:
                bound = group.estimate + sign * group.critical * group.se
                np.testing.assert_allclose(group[column], bound, rtol=0, atol=1e-9)
        else:
            assert group[["critical", "sim_lo", "sim_hi"]].isna().all().all()
        for row in group.itertuples():
            a, _, b = row.name.partition("-")
            expected = score[a] - score[b] if b else score[a]
            assert row.estimate == pytest.approx(expected, abs=1e-9)
            assert row.se > 0 and row.lo < row.estimate < row.hi
