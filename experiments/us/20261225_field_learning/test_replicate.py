"""Crossed sums of squares, schedule identity and objective effects."""

import numpy as np
from replicate import ARCH, CELLS, ORDER, experiments, group, LOSS
from replicate_scores import (
    split,
    factorial_scores,
    loss_scores,
    objective_differences,
    FAMILY,
    Increment,
)


def test_schedule_and_variance():
    a = list(experiments())
    assert len(set(a)) == len(a) == 46
    assert len({group(*k) for k in a}) == 46
    assert {k[0] for k in a} == set(ARCH) | set(LOSS)
    for j, s in enumerate(ORDER):
        members = list(experiments(j))
        assert len(members) == 23 and all(k[2] == s for k in members)
        assert not any(k[1] == s for k in members if k[0] in ARCH)
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result = split(x)
    assert (
        result["ss_init"] == 16
        and result["ss_order"] == 1.5
        and result["ss_residual"] == 0
    )
    assert result["archived"] == 2.5
    m = split(np.array([[1.0, -1.0], [-1.0, 1.0], [0, 0]]))
    assert m["ss_init"] == m["ss_order"] == 0 and m["ss_residual"] == 4


def test_loss_algebra():
    d = objective_differences(
        {
            "111": 1,
            "marginal": 1.2,
            "no_increment": 2,
            "no_composite": 1.5,
            "no_both": 3,
            "point_only": 3.4,
            "no_auxiliary": 0.8,
        }
    )
    assert d["increment_effect"] == -1.25
    assert d["composite_effect"] == -0.75
    assert d["interaction"] == 0.5


def mock():
    rng = np.random.default_rng(9011)
    ts = np.arange(162) * 24
    q = rng.normal(scale=0.2, size=(34, 8))
    y = rng.normal(size=(len(ts), len(q), 7))
    y[rng.random(y.shape) < 0.08] = np.nan
    y[:, 0, :] = np.nan

    def loader(tag, init, order):
        # Reproducible independent draws for each synthetic fit.
        key = sum((i + 1) * ord(v) for i, v in enumerate(tag))
        return np.random.default_rng([key, init, order]).normal(size=y.shape)

    return ts, q, y, loader


def test_crossing_and_loss():
    ts, q, y, loader = mock()
    raw, var, paired = factorial_scores(ts, q, y, loader, draws=128)
    assert len(raw) == len(CELLS) * (len(ARCH) + 7 + 4)
    assert len(var) == len(paired) and np.isfinite(paired.estimate).all()
    details, risks = loss_scores(ts, q, y, loader, draws=128)
    assert len(FAMILY) == risks.sim_lo.notna().sum() == 8
    a = var[(var.model == "111") & (var.endpoint == "now")].archived.item()
    b = risks[
        (risks.lead == "0") & (risks.term == "111") & (risks.metric == "station")
    ].estimate.item()
    np.testing.assert_allclose(a, b, atol=1e-12)
    assert len(details) > 0


def test_direct_midpoint():
    ts, q, y, loader = mock()
    inc = Increment(ts, q, y, draws=128)
    p = loader("111", 17, 17)
    result = inc.evaluate(p)
    h = 6
    keep = (np.isfinite(y).sum(0) >= 120)[:, h]
    dy = y[:, inc.i, h] - y[:, inc.j, h]
    dm = p[:, inc.i, h] - p[:, inc.j, h]
    valid = np.isfinite(dy) & keep[inc.i] & keep[inc.j]
    for b in (0, 1, 3, 51):
        weights = inc.B.B[b, inc.B.t, None] * inc.part[b, inc.map.argmax(1)][None, :]
        value = np.sqrt(np.average((dm - dy)[valid] ** 2, weights=weights[valid]))
        np.testing.assert_allclose(result["6"]["increment"][b], value, atol=1e-12)
