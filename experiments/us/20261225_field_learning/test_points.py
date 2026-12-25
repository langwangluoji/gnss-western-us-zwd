"""Synthetic end-to-end analysis independent of the protected station archives."""

import numpy as np
from catalog import ALL, FIXED, SEEDS, COHORTS, composite
from domain import utc
from point_analysis import macro_tables, record_coverage
from resampling import PRIMARY


def fake():
    gen = np.random.default_rng(232)
    q = gen.uniform(-1.0, 1.0, (38, 8))
    lat = 37.7 + q[:, 1] * 6
    dates = np.arange(utc("2025-01-01"), utc("2026-11-01"), 24)
    y = 100 + gen.standard_normal((len(dates), len(q), 7)) * 25
    clean = y.copy()
    y[gen.uniform(size=y.shape) < 0.04] = np.nan
    y[:, :2] = np.nan
    y[119:, 0, :] = np.nan
    y[:119, 0, :] = clean[:119, 0, :]
    y[120:, 2, :] = np.nan
    y[:120, 2, :] = clean[:120, 2, :]
    y[368:, 3, :] = np.nan

    def reader(name, geo):
        for seed in [0] if name in FIXED else SEEDS:
            model = np.random.default_rng(194 * ALL.index(name) + seed)
            yield seed, clean + model.standard_normal(y.shape) * model.uniform(8, 12)

    return dict(ts=dates, q=q), y, lat, reader


def test_eligibility_and_sign():
    sample, y, lat, reader = fake()
    coverage, balanced = record_coverage(y, sample["ts"], lat)
    pooled = coverage.query("side=='all' and period=='pooled'")
    assert (pooled.eligible120 == 36).all() and np.max(balanced) <= 34
    tables, meta = macro_tables(sample, y, lat, reader=reader, draws=72)
    assert meta["time_groups"] == 48
    estimates = tables["means"]
    ci = tables["mean_ci"]
    base = ci.query(
        "region=='all' and sampling=='two_way' and endpoint=='now'"
    ).set_index("name")
    assert set(base[base.sim_lo.notna()].index) == set(PRIMARY)
    for name in ("111", "wave", "kriging", "attention"):
        err = []
        for seed, p in reader(name, lat):
            e = p - y
            err.append(np.mean(np.sqrt(np.nanmean(e[:, 2:, 0] ** 2, axis=0))))
        np.testing.assert_allclose(
            np.mean(err), estimates.query("region=='all' and model==@name").now.item()
        )
    for control in ("wave", "kriging", "attention"):
        expected = (
            estimates.query("region=='all' and model=='111'").now.item()
            - estimates.query("region=='all' and model==@control").now.item()
        )
        np.testing.assert_allclose(
            base.loc["111-" + control, "estimate"], expected, atol=1e-12
        )
    for name in ("opposite_relative", "same_absolute", "111"):
        assert set(estimates[estimates.model == name].region) == set(COHORTS)


def test_transfer_mapping():
    latitude = np.array([31.0, 37.74999, 37.75, 40.0])
    use_north, a, b = composite("opposite_relative", latitude)
    assert a == "north_relative" and b == "south_relative"
    np.testing.assert_array_equal(use_north, [True, True, False, False])
    reverse, c, d = composite("same_absolute", latitude)
    assert c == "north_absolute" and d == "south_absolute"
    np.testing.assert_array_equal(reverse, ~use_north)
