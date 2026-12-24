"""Tests of the independent pre-year and response refinements using development data."""

import numpy as np
from background import evaluation_set
from compare import windows
from daily import LAYOUTS
from dependence import template, ranked
from memory_response import inputs_at, smoother, variability, unconstrained
from state import get
from terrain_cycle import NAMES, linear_maps, compose_calendar, simplex


def selection():
    yr = 2017
    key = next(iter(LAYOUTS))
    z, r, q, _ = evaluation_set(yr, key)
    f = get(yr, key)
    f.pop("labels")
    return f, z, r, q


def test_block_deletion_kriging():
    _, _, r, q = selection()
    r = r.iloc[:70].copy()
    r.loc[5, "physical_group"] = r.iloc[0].physical_group
    use = (r.physical_group == r.iloc[0].physical_group).values
    for name in NAMES:
        w, loo = linear_maps(r, q.iloc[:6], name)
        np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-6)
        exact, _ = linear_maps(r[~use], r[use], name, False)
        np.testing.assert_allclose(loo[use][:, ~use], exact, rtol=1e-7, atol=1e-7)
        assert np.all(loo[np.ix_(use, use)] == 0)


def test_seasonal_weights_use_preyear_only():
    f, z, r, q = selection()
    cut = int(f["cut"])
    orig = f["orig"][:10]
    a, wa = compose_calendar(z[:cut], r, q.iloc[:7], orig, cut)
    b, wb = compose_calendar(z, r, q.iloc[:7], orig, cut)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    for k in wa:
        np.testing.assert_array_equal(wa[k], wb[k])
        np.testing.assert_allclose(wa[k].sum(-1), 1.0, atol=1e-7)
        assert wa[k].min() >= 0.0
    np.testing.assert_allclose(simplex(np.ones((2, 3, 6)), np.ones(2)), 1 / 6)


def test_inputs_cannot_see_tomorrow():
    f, z, r, q = selection()
    t = int(f["orig"][8]) + 1
    a = inputs_at(f, z, r, q.iloc[:8])
    f["orig"] = f["orig"][:9]
    b = inputs_at(f, z[:t], r, q.iloc[:8])
    np.testing.assert_allclose(b, a[:9], rtol=2.0e-6, atol=1.0e-6)
    assert b.shape == (9, 8, 24)
    assert np.isfinite(b).all()


def test_lead_operator():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(1000, 10))
    b = variability(a, 700)
    np.testing.assert_array_equal(variability(a[:703], 700), b[:703])
    for state in [True, False]:
        m = smoother(state)
        assert m.shape == (90, 90) and (m >= 0).all()
        np.testing.assert_allclose(m.sum(0), 1.0)
    u = np.ones((10, 3, 24))
    f = dict(
        season=np.ones((100, 3)) * 40,
        scale=np.ones((100, 3)) * 10,
        bank=np.zeros((10, 3, 10, 14)),
        tail=np.zeros((10, 3, 4, 14)),
    )
    coef = np.zeros((94, 90))
    coef[0, -1] = 1.0
    p = unconstrained(f, u, coef)
    np.testing.assert_array_equal(p[..., :-1], windows(f["season"])[..., :-1])
    np.testing.assert_array_equal(p[..., -1], 50.0)


def test_copula_hold_marginals():
    rng = np.random.default_rng(33)
    a = rng.normal(size=(500, 90))
    q = np.sort(a[:199], axis=0).T
    quantiles = np.maximum(0.0, 0.5 + q)
    for m in template(a).values():
        sample = ranked(m, {"q": q})
        np.testing.assert_array_equal(
            np.sort(np.maximum(0.0, 0.5 + sample), axis=0), quantiles.T
        )
