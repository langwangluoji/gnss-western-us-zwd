"""Forward constraints, explicit seasonal fallbacks, and exact projection checks."""

import numpy as np
import pytest
from carry import (
    ARMS,
    MONTH,
    GROUPS,
    Labels,
    covariance,
    directions,
    projection,
    select_input,
    solve_projection,
    trajectory,
    windows,
)
from scipy.optimize import minimize


def test_optimizer_matches_quadratic_program():
    rng = np.random.default_rng(1234)
    for _ in range(18):
        v = rng.normal(size=(80, 4))
        v[:, 3] += rng.normal() * v[:, 0] + rng.random() * v[:, 1]
        c = v.T @ v / len(v)
        a = c[:3, :3] + 0.25 * np.diag(c.diagonal()[:3])
        b = c[:3, 3]
        for allowed in set(ARMS.values()):
            if not allowed:
                continue
            actual = solve_projection(c, allowed)
            assert (actual >= 0).all() and actual.sum() <= 1.0 + 1.0e-9
            bounds = [(0.0, 1.0) if i in allowed else (0.0, 0.0) for i in range(3)]

            def loss(x):
                return x @ a @ x - 2 * x @ b

            check = minimize(
                loss,
                x0=np.zeros(3),
                bounds=bounds,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda x: 1.0 - x.sum()},
                tol=1.0e-12,
            )
            assert check.success
            np.testing.assert_allclose(loss(actual), loss(check.x), atol=1.0e-7)


def sample():
    rng = np.random.default_rng(271)
    climate = 80 + rng.normal(size=(365, 9))
    scale = np.full_like(climate, 20.0)
    d = dict(
        mu=climate,
        season=climate + 3.0,
        twelve=climate - 1.0,
        scale=scale,
        features=rng.normal(size=(275, 9, 220)),
        y=climate + 2 * rng.normal(size=climate.shape),
    )
    near = rng.normal(size=(275, 9, 7))
    gru = rng.normal(size=(275, 9, 90))
    return d, near, gru


def test_no_target_information():
    d, near, gru = sample()
    with pytest.raises(AssertionError):
        directions(d, near, gru, "season")
    value = directions(select_input(d), near, gru, "season")
    d["y"][:] = np.nan
    second = directions(select_input(d), near, gru, "season")
    for a, b in zip(value, second):
        np.testing.assert_array_equal(a, b)


def test_design_and_zero_case():
    d, n, g = sample()
    d["features"][:, :, : 6 * 14 : 14] = 1.0
    fields = directions(select_input(d), n, g, "mean")
    c, f, p, v = fields
    assert MONTH.sum() == pytest.approx(1.0)
    assert v.shape == (275, 9, 4, 3)
    np.testing.assert_allclose(v[..., 2], 20.0)
    params = projection(np.stack([np.repeat(np.eye(4)[None], 4, axis=0)] * 2))
    for k in ARMS:
        pred = trajectory(fields, k, params)
        np.testing.assert_array_equal(pred[:, :, :7], f)
        np.testing.assert_array_equal(pred[:, :, 7:], c[:, :, 7:])
    np.testing.assert_array_equal(trajectory(fields, "raw_late")[..., 30:], p[..., 30:])
    np.testing.assert_array_equal(
        trajectory(fields, "raw_postweek")[..., 7:], p[..., 7:]
    )
    params["carry"][:, 0] = 0.33
    pred = trajectory(fields, "carry", params)
    np.testing.assert_allclose(
        pred[:, :, 7:] - c[:, :, 7:],
        np.broadcast_to(
            0.33 * (f - c[:, :, :7]).mean(-1, keepdims=True), pred[:, :, 7:].shape
        ),
    )
    assert len(GROUPS) == 4


def test_support_and_normalized_moments():
    d, n, g = sample()
    d["y"][:100, 3] = np.nan
    d["y"][:, 1] = np.nan
    f = directions(select_input(d), n, g, "season")
    obs = Labels(d)
    gram, details = covariance(f, obs)
    np.testing.assert_allclose(gram[:, 3, 3], 1.0)
    assert np.linalg.eigvalsh(gram).min() > -1.0e-8
    assert (details[:, 1] == 8).all()
    a = obs.score(f[1])
    b = obs.score(np.concatenate([f[1], windows(d["mu"])[..., 7:]], -1))
    np.testing.assert_allclose(a.rmse, b.rmse[:3])
