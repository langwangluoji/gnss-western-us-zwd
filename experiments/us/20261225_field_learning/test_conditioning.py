import numpy as np
import pytest

from conditioning import (
    ANALYTIC,
    history,
    distinct,
    condition,
    directional,
    blocks,
    field_prior,
    update,
)
from likelihood import matrices, atoms, combine
from spectral import basis, covariance
from spectral_fit import parameters
from assess_law import fitted_ml
from innovations import trajectory
from field_law import dense


def test_no_previous_visit():
    rng = np.random.default_rng(151)
    z = rng.normal(size=(401, 12))
    rows = np.array([336, 342, 373, 399])
    first = np.arange(12) < 5
    nxt = np.array([6, 7, 11])
    z[342, 6] = np.nan
    prior = history(z, rows, first, nxt, "prior")
    b = history(z, rows, first, nxt, "current")
    c = history(z, rows, first, nxt, "history")
    for j, hour in enumerate(rows):
        copy = z.copy()
        copy[:hour, nxt] = 9000
        copy[hour + 1 :] = 8000
        probe = history(copy, rows[j : j + 1], first, nxt, "current")
        np.testing.assert_array_equal(b[j], probe[0])
        np.testing.assert_array_equal(c[j, nxt], z[hour - 336 : hour + 1, nxt].T)
        np.testing.assert_array_equal(b[j, nxt, -1], z[hour, nxt])
        assert np.isnan(prior[j, ~first, :]).all()
        assert np.isnan(b[j, ~first, :-1]).all()
        np.testing.assert_array_equal(b[j, first], z[hour - 336 : hour + 1, first].T)
    with pytest.raises(ValueError):
        history(z, np.array([302]), first, nxt, "current")


def test_group_rule():
    first = np.arange(8) < 2
    second = np.arange(8) < 7
    groups = np.array([1, 3, 1, 2, 2, 4, 3, 5])
    np.testing.assert_array_equal(distinct(first, second, groups), [3, 5])


def test_restriction():
    rng = np.random.default_rng(890)
    x = rng.normal(size=(30, 18))
    k = x @ x.T + np.eye(30)
    std = np.sqrt(np.diag(k))
    c = k / std[:, None] / std[None, :]
    v = c[:9, :9]
    p = c[9:, :9].reshape(3, 7, 9)
    e = rng.normal(size=9)
    a = condition(v, p, e)
    order = rng.permutation(9)
    take = np.array([2, 0])
    b = condition(v[np.ix_(order, order)], p[take][:, :, order], e[order])
    for t, u in zip(a, b):
        np.testing.assert_allclose(t[take], u, atol=1e-14)
    for sel in (np.arange(9), np.array([], dtype=int)):
        mu, sd = condition(v[np.ix_(sel, sel)], p[:, :, sel] * 0, e[sel])
        assert np.all(mu == 0) and np.all(sd == 1)


def test_dense_update():
    rng = np.random.default_rng(379)
    n = 8
    g = rng.uniform(-0.6, 0.6, (24, 8))
    q = rng.uniform(-0.6, 0.6, (n + 6, 8))
    valid = rng.random((3, len(g))) > 0.08
    use = np.array([True, False, True, True, False, True])
    weights = fitted_ml()
    w = np.asarray(weights["field_ml"])
    x = parameters()["full"]
    s = combine(atoms(matrices(g, q), valid[1]), weights)
    first = field_prior(g, q, valid, weights)(1)
    a = basis(q, w)
    d = directional(q, n, w, x)
    phi = rng.normal(size=(len(q), 7, 5)) * 0.15
    rho = rng.uniform(-0.4, 0.85, (len(q), 7))
    L = np.linalg.cholesky(trajectory(phi, rho))
    unit = np.eye(len(q))
    mix = np.einsum("iab,ij->iajb", L, unit).reshape(7 * len(q), -1)
    obs = rng.normal(50, 10, len(use))
    obs[~use] = np.nan
    raw = rng.normal(45, 5, (len(q), 7))
    sd = rng.uniform(3, 18, raw.shape)
    issued = update(raw, sd, phi, rho, obs, first, d)
    assert tuple(issued) == ANALYTIC
    for mode, r, p in blocks(phi, rho, n, first, d, use):
        if mode == "neural":
            C = dense(np.linalg.cholesky(trajectory(phi, rho, local=True)), None, phi)
        elif mode in ("spectral", "reverse"):
            k = x * [1, -1, -1] if mode == "reverse" else x
            S = covariance(s["field_ml"], a, k)
            idx = np.arange(len(S)).reshape(7, -1).T.ravel()
            C = mix @ S[np.ix_(idx, idx)] @ mix.T
        else:
            C = dense(L, s[mode + "_ml"])
        np.linalg.cholesky(C)
        loc = (n + np.flatnonzero(use)) * 7
        np.testing.assert_allclose(r, C[np.ix_(loc, loc)], atol=1e-14)
        np.testing.assert_allclose(p.reshape(n * 7, -1), C[: n * 7, loc], atol=1e-14)
        full = C * np.outer(sd.ravel(), sd.ravel())
        joint = full[: 7 * n, loc]
        factor = np.linalg.solve(full[np.ix_(loc, loc)], joint.T)
        mean = raw[:n].ravel() + factor.T @ (obs[use] - raw.ravel()[loc])
        cov = full[: 7 * n, : 7 * n] - joint @ factor
        np.testing.assert_allclose(issued[mode][0].ravel(), mean, atol=1e-12)
        np.testing.assert_allclose(
            issued[mode][1].ravel(), np.sqrt(np.diag(cov)), atol=1e-12
        )


def test_update_score_and_shared_masks(monkeypatch):
    import condition_scores as score

    rng = np.random.default_rng(2521)
    q = rng.normal(size=(7, 8))
    clock = np.arange(185) * 24
    raw = dict(ts=clock, q=q)
    y = rng.normal(100, 18, (len(clock), len(q), 7))
    y[np.arange(0, 160, 3), 1] = np.nan
    y[np.arange(0, 155, 2), 0] = np.nan
    y[:21, 3:5] = np.nan
    ix = np.arange(0, len(y), 2)
    monkeypatch.setattr(score.thinning, "sample", lambda x: (ix, None, None))
    shape = y[ix].shape
    group = rng.normal(90, 15, (len(score.MODES), 2, *shape))
    group[:, 1] = rng.uniform(9, 15, size=group[:, 1].shape)
    group[score.MODES.index("spectral"), ..., 0] = group[
        score.MODES.index("field"), ..., 0
    ]
    group[score.MODES.index("reverse"), ..., 0] = group[
        score.MODES.index("field"), ..., 0
    ]
    base = group.copy()
    fits, metrics, pk = score.analyse(raw, y, loader=lambda name, s: group, draws=140)
    np.testing.assert_array_equal(base, group)
    keep = (np.isfinite(y).sum(0) >= 120) & (np.isfinite(y[ix]).sum(0) >= 30)
    assert np.all(~keep[0]) and np.all(keep[1])
    v = (group[0, 0] - y[ix]) ** 2
    m = np.sqrt(np.nanmean(v, axis=0))
    truth = np.mean(m[keep[:, 0], 0])
    selected = metrics[(metrics.lead == "now") & (metrics.name == "random:prior")]
    np.testing.assert_allclose(selected.estimate.item(), truth)
    assert metrics.sim_hi.notna().sum() == 12
    use = (pk.name == "mse") & (pk.lead == 0) & (pk.method == "prior")
    np.testing.assert_allclose(pk[use].estimate, np.nanmean(v[:, keep[:, 0], 0]))
    assert len(fits) == len(score.MODES) * 16
