"""Test site and lead responses without using any evaluation outcome."""

import numpy as np
import pytest

from adaptive_memory import (
    CHANNELS,
    LAGS,
    paired_correlation,
    proxy_design,
    current,
    local_maps,
    GROUPS,
    GROUPS_X,
)
from time_response import (
    build_input,
    decision,
    earlier,
    exposure,
    fit_moments,
    moments,
    predict,
    screen,
)
from adjusted import forecast_names, predicted, names
from refit import selection
from embargo import require_release
from observations import truth
from casework import Frame
from out_profiles import fetch
import pandas as pd


def test_pre_release_refusal():
    from embargo import MARKER

    if MARKER.is_file():
        pytest.skip("After release this historical refusal check no longer applies")
    for action in [
        require_release,
        lambda: truth("east", 2017),
        lambda: fetch(Frame("japan", "sonde", 2017)),
    ]:
        with pytest.raises(RuntimeError, match="remain sealed"):
            action()


def test_bins_match_past_proxy_and_future_averages():
    rng = np.random.default_rng(193)
    z = rng.normal(size=(845, 4, 2))
    idx = np.array([364, 500, 730])
    x, y = proxy_design(z, idx)
    v = np.zeros((len(idx), 4, 220))
    for j, t in enumerate(idx):
        for k, (lo, hi) in enumerate(LAGS):
            for q, channel in enumerate(CHANNELS):
                v[j, :, 14 * k + channel] = z[t - hi : t - lo + 1, :, q].mean(0)
        for k, (lo, hi) in enumerate(GROUPS):
            np.testing.assert_allclose(y[j, :, k], z[t + lo : t + hi + 1, :, 0].mean(0))
    np.testing.assert_allclose(current(v), x, atol=1.0e-10)
    z[500, 1] = np.nan
    u, w = proxy_design(z, idx)
    assert np.isnan(u[1, 1, 0]) and np.isfinite(w).all()


def test_local_design_stability_and_mask():
    rng = np.random.default_rng(55)
    a = rng.normal(size=(8, 4, 220, 14))
    a[..., 10] = a[..., 0]
    gram = a.transpose(0, 1, 3, 2) @ a / 220.0
    ok = np.ones((8, 4), bool)
    ok[:6, 3] = False
    gram[~ok] = 0
    coef, w, w0 = local_maps(gram, ok, GROUPS_X["local"])
    assert np.all(coef[3] == 0.0) and np.all(coef[:, 5:] == 0.0)
    assert np.all(w <= 1.0) and np.all((w0 >= 0) & (w0 <= w))
    assert np.all(w[:3, 0] > 0.95) and np.all(coef[:3, 0, 0] > 0.60)
    a0 = np.arange(12.0)[:, None]
    b0 = a0.copy()
    b0[0] = np.nan
    z, n = paired_correlation(a0, -b0)
    assert z[0] == -1.0 and n[0] == 11


def test_covariate_scale_and_regularization_do_not_use_query_history():
    with pytest.raises(AssertionError):
        build_input({"y": np.zeros(2)}, None, None)
    a, l = earlier("east", 2013, 0)
    gram, s = moments(a, l)
    fit = fit_moments(gram, s)
    np.testing.assert_allclose(np.ravel(fit["lead"]), gram[:, 0, -1] / gram[:, 0, 0])
    np.testing.assert_allclose(exposure(a, "cut3", fit)[0, 0], [1, 1, 1, 0, 0, 0, 0])
    raw = predict(a, "raw", "zero", fit)
    np.testing.assert_array_equal(raw[..., 7:], a["c"][..., 7:])
    np.testing.assert_allclose(raw[..., :7], a["d"] + a["c"][..., :7], atol=0.0001)
    for tag in ["lead", "lag", "context"]:
        p = exposure(a, tag, fit)
        assert p.min() >= 0 and p.max() <= 1.15
    assert not {"labels", "y", "target", "obs"} & set(a)


def test_rules_and_report_replay():
    from transfer_setup import HERE

    d = decision()
    assert selection()["selected"] == "early"
    for name in ["near", "late"]:
        t = pd.read_csv(HERE / f"time_{name}_validation.csv").assign(fold=0)
        out, _, _ = screen(t, near=name == "near")
        assert d[name]["selected"] == out["selected"]
        assert d[name]["eligible"] == out["eligible"]
        for tag, metric in out["rank"].items():
            assert abs(metric - d[name]["rank"][tag]) < 1.0e-7
    a, l = earlier("west", 2014, 2)
    pred = dict(predicted(a, d))
    assert set(pred) == set(forecast_names()) and set(names(d)) <= set(pred)
    assert all(np.isfinite(v).all() for v in pred.values())
