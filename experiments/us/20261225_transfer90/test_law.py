"""Checks of shared-year resampling, probabilistic ranking and support rules."""

import numpy as np
import pandas as pd
from temporal_law import (
    covariance,
    mean_variance,
    rank_parameters,
    templates,
    gaussian_paths,
    fit_grid,
    GRID,
    NAMES,
    valid,
)
from intervals import combine, intervals, signflip, prefix, blocks
from out_profiles import matching


def test_lagged_law_of_mean():
    for r in (0.0, 0.3, 0.8, 0.98):
        for f in (0.0, 0.15, 0.99):
            for n in (1, 7, 30, 90):
                x = covariance(r, f, n)
                assert np.all(np.linalg.eigvalsh(x) > 0)
                np.testing.assert_allclose(x.mean(), mean_variance(r, f, n))
    rng = np.random.default_rng(71)
    z = gaussian_paths(rng.normal(size=(25000, 90)), rng.normal(size=25000), 0.48, 0.12)
    params, c = rank_parameters(z)
    assert abs(params["r"] - 0.48) < 0.016
    assert abs(params["f"] - 0.12) < 0.008
    ratios = np.var(z.mean(1))
    assert abs(ratios - mean_variance(0.48, 0.12, 90)) < 0.012


def test_same_quantiles_across_templates():
    rng = np.random.default_rng(439)
    z = rng.normal(size=(1000, 90))
    sd = rng.uniform(0.05, 2.0, size=z.shape)
    q = fit_grid(z * sd, sd)
    np.testing.assert_allclose(q[:90], np.quantile(z, GRID, axis=0).T)
    target = (z * sd).sum(1) / sd.sum(1)
    np.testing.assert_allclose(q[list(NAMES).index("D1-90")], np.quantile(target, GRID))
    p, c = rank_parameters(z)
    ranks = templates(z, p)
    assert len(ranks) == 13
    for k, r in ranks.items():
        arr = np.take_along_axis(q[:90].T, r, axis=0)
        np.testing.assert_array_equal(np.sort(arr, axis=0), q[:90].T)
    a = np.ones((365, 3))
    a[65:, 1] = np.nan
    a[::80, 2] = np.nan
    mask = valid(a)
    assert mask[:, 0].all() and not mask[:, 1:].any()


def test_hierarchical_draws_and_interval():
    rng = np.random.default_rng(32)
    years = rng.normal(size=(9, 3))
    draws = np.repeat(years[:, None], 257, axis=1)
    d = combine(years, draws)
    np.testing.assert_allclose(d["years"], d["combined"], atol=1.0e-12)
    np.testing.assert_allclose(d["combined"].mean(0), years.mean(0), atol=1.0e-12)
    d1 = combine(years[:, 0:1], draws[:, :, 0:1])
    np.testing.assert_allclose(d1["combined"][:, 0], d["combined"][:, 0], atol=1.0e-12)
    ci = intervals(years, d["combined"])
    assert (ci["sim_high"] >= ci["gain"]).all()
    p, maximum = signflip(np.ones((9, 2)))
    np.testing.assert_allclose(p, 1.0 / 256.0)
    np.testing.assert_equal(p, maximum)
    assert prefix([True, True, False, True]) == 2
    assert prefix([False, False]) == 0 and prefix([True] * 90) == 90
    w = blocks(2019, 275, 90, 199)
    assert (w.sum(1) == 275).all() and np.array_equal(w, blocks(2019, 275, 90, 199))


def test_matching_uses_actual_pair_and_shared_support():
    n = 7
    d = pd.DataFrame(
        dict(
            station="X",
            nominal=pd.date_range("2018-01-01", periods=n, freq="12h"),
            qc="pass",
            minutes=-30,
            status="pass",
            same_surface=True,
            valid_local=True,
            close_surface=True,
            ZWD=np.arange(n),
            integral=np.arange(n) + 0.01,
            joined=np.arange(n) - 0.03,
        )
    )
    d["release"] = d.nominal - pd.Timedelta(minutes=30)
    d.loc[3, "status"] = "missing"
    y = matching(d)
    assert ((y.loc[y["case"] == "provided", "z"]).to_numpy() == [1.5, 5.5]).all()
    assert y[y["case"] == "independent"].shape[0] == 2
    assert y[y["case"] == "wider_local"].shape[0] == 3
