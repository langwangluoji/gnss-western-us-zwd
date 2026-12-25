"""Analytic, numerical and synthetic-data checks of the marginal correction."""

import numpy as np
from scipy.optimize import check_grad
from margin_folds import coordinates
from margin_cal import design, fit, objective, transform
from margin_scores import panel, scalar_scores, NAMES, differences, joint_scores
from resampling import Blocks, Macro


def test_nearest_sign_and_mask():
    q = np.array([[0.01, 0, 1.0], [0.03, 0, 0]])
    g = np.array([[0, 0, 1.2], [0.04, 0, 0]])
    active = np.array([[True, True], [True, False], [False, True]])
    np.testing.assert_allclose(
        coordinates(g, q, active),
        [[[10, -0.6], [10, 0]], [[10, -0.6], [30, -3.6]], [[30, 3], [10, 0]]],
        atol=1e-12,
    )


def test_convex_calibration():
    rnd = np.random.default_rng(7)
    n = 4600
    gap = rnd.normal(size=(n, 2))
    gap[:, 0] = np.abs(gap[:, 0]) * 100
    p = rnd.normal(70, 48, n)
    sd = rnd.uniform(4, 30, n)
    B = design(gap, p, sd)
    z = rnd.normal(0.25, 1.37, n)
    u = np.r_[rnd.uniform(0.75, 1.6, 16), rnd.normal(0, 0.2, 16)]
    f = lambda x: objective(x, B, z, True)
    assert check_grad(lambda t: f(t)[0], lambda t: f(t)[1], u) < 1.0e-6
    a = fit(z, B, "affine_x")
    b = fit(z, B, "affine")
    assert a["penalized"] <= b["penalized"] + 1.0e-7 and b["risk"] < np.mean(z**2) / 2
    for item in [a, b]:
        v, s = transform(p, sd, B, item)
        risk = 0.5 * (((p + sd * z) - v) / s) ** 2 + np.log(s / sd)
        np.testing.assert_allclose(np.mean(risk), item["risk"], atol=1.0e-10)
        assert item["gap_nats"] < 1.0e-6
    assert abs(1 / b["inverse"][0] - z.std()) < 0.02


def test_score_restriction_dense():
    rng = np.random.default_rng(14)
    nt, n, k = 93, 12, 7
    mu = rng.normal(80, 30, (nt, n, k))
    s = rng.uniform(5, 15, size=mu.shape)
    y = mu + s * rng.normal(size=mu.shape)
    f = rng.normal(0, 0.07, (*mu.shape, 16))
    r = rng.uniform(0.2, 0.8, size=mu.shape)
    q = rng.normal(size=(n, 8))
    x = np.arange(nt) * 24
    bank = {key: (mu + 0.5 * i, s * (1 + 0.04 * i)) for i, key in enumerate(NAMES)}
    y[5:10, :6, -1] = np.nan
    y[30:60, 1, 2] = np.nan
    y[50:, :, 0] = np.where(
        rng.random(size=y[50:, :, 0].shape) < 0.1, np.nan, y[50:, :, 0]
    )
    B = Blocks(x, q, draws=127)
    M = Macro(B, np.isfinite(y), 15)
    rows = scalar_scores(y, bank, M)
    stats = differences(rows["nll", "now"], True)
    assert stats.sim_lo.notna().sum() == 4
    C = np.broadcast_to(0.8 * np.eye(n) + 0.2, (7, n, n))
    scores, count = joint_scores(y, bank, r, f, lambda i: C, M)
    # Both the imposed block and the random outages can remove entire issues.
    expected = sum(sum(all(np.isfinite(row)) for row in series) >= 8 for series in y)
    assert count == expected and count <= nt - 5
    for law in ("neural", "field_ml"):
        assert np.isfinite(scores[law, "nll"]["affine_x"]).all()
        assert scores[law, "nll"]["original"][0] > 0
        for name in NAMES:
            mu0, sd0 = bank[name]
            single = {name: (mu0[0], sd0[0])}
            assert np.isfinite(
                panel(y[0], single, r[0], f[0], C, True)[law, name]
            ).all()
