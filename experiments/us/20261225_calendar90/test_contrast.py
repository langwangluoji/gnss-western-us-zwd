"""Late sensitivity tests on synthetic data; no evaluation archive is read."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from contrast_fit import learn
from contrast_state import POINT, inputs, update, weight, deviations, ridge
from contrast_score import interval_metrics, score
from annual_surface import build
from test_annual_surface import fixture
from test_score_calendar import synthetic


def data():
    rng = np.random.default_rng(1703)
    n = 350
    x = rng.normal(size=(n, 6))
    f = rng.normal(size=(n, 8))
    f[:, :4] = np.eye(4)[np.arange(n) % 4]
    w = np.full(n, 1.0 / n)
    y = rng.normal(0.0, 0.25, n) + x[:, 0] * 0.03 + x[:, 4] * 0.05
    return dict(
        y=y,
        x=x.astype(float),
        f=f,
        v=np.c_[x, rng.normal(size=(n, 6))],
        w=w,
        dx=x[:, 3:],
        dy=y,
        dw=w,
        sd=np.full(n, 24.0),
    )


def test_scale_and_update():
    d = data()
    p = learn(d, [0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    a = d["x"], d["v"], d["f"]
    u = update(a, a, p)
    for k in ("original", "scaled", "within"):
        assert np.isclose(np.mean((u["unit_" + k] * d["sd"]) ** 2), 1.0)
    np.testing.assert_array_equal(u["scaled"], u["scaled_previous"])
    np.testing.assert_array_equal(u["var_current"], u["var_previous"])
    np.testing.assert_allclose(u["combined"], u["common"] + u["within"])
    assert np.max(u["var_current"] / u["var_base"]) <= 1.5 + 1.0e-6
    factors = np.arange(1, 7)
    np.testing.assert_allclose(
        ridge(d["x"] * factors, d["y"], d["w"]) * factors, p["scaled"], atol=1.0e-8
    )


def test_contrast_after_spatial_translation():
    rng = np.random.default_rng(57)
    x = rng.normal(size=(70, 20, 4))
    mask = rng.random((70, 20)) < 0.6
    folds = np.arange(20) % 4
    y = x + rng.normal(size=(70, 4, 4))[:, folds]
    a, m = deviations(x, mask, folds)
    b, n = deviations(y, mask, folds)
    np.testing.assert_array_equal(m, n)
    np.testing.assert_allclose(a[m], b[m], atol=1.0e-12)
    assert (weight(m)[~m] == 0).all()
    for j in range(4):
        s = folds == j
        np.testing.assert_allclose((a[:, s] * m[:, s, None]).sum(1), 0.0, atol=1.0e-12)


def test_energy_prefix():
    z, h, r, q, o, cut = fixture()
    s = build(z[:cut], r, q, o, cut)
    i = 16
    one = build(z[:cut], r, q, o[i : i + 1], cut)
    for displaced in (True, False):
        full = inputs(s, z, q, "france", displaced)
        single = inputs(one, z[: o[i] + 1], q, "france", displaced)
        for a, b in zip(full, single):
            np.testing.assert_allclose(a[i], b[0], atol=1.0e-8)


def test_scores_and_censoring():
    for loc, sd, target in [(1.0, 9.0, 0.0), (3.0, 10.0, 4.0), (8.0, 2.0, 15.0)]:
        expected = (
            quad(lambda v: ndtr((v - loc) / sd) ** 2, 0.0, target)[0]
            + quad(lambda v: ndtr((loc - v) / sd) ** 2, target, np.inf)[0]
        )
        crps = interval_metrics(np.array([loc]), np.array([sd]), np.array([target]))[
            "crps"
        ]
        assert float(crps[0]) == pytest.approx(expected, abs=1.0e-8)
    p = synthetic()
    x = np.full((p.n, p.m), 0.5 / 15.0)
    d = {k: x for k in POINT}
    d.update(var_base=x * 8.0, var_previous=x * 8.0, var_current=x * 8.0)
    t, v, y, draw = score(p, d, reps=23)
    assert len(t) == 22 and len(v) == 3 and y.shape == (3,) and draw.shape == (23, 3)
    ref = next(z for z in t if z["mode"] == "complete" and z["model"] == "calendar")
    scaled = next(z for z in t if z["mode"] == "complete" and z["model"] == "scaled")
    assert np.isclose(y[0], ref["rmse"] - scaled["rmse"])
    assert y[-1] == 0.0 and np.all(draw[:, -1] == 0.0)
