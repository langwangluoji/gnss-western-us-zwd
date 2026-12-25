import numpy as np
import pytest

from continuity import local_fraction, check_repeat, moments
from field_law import dense
from innovations import trajectory
from likelihood import atoms, matrices, combine
from assess_law import fitted_ml


def test_coincident_limit():
    rng = np.random.default_rng(7216)
    g = rng.uniform(-0.5, 0.5, size=(32, 8))
    q = rng.uniform(-0.5, 0.5, size=(2, 8))
    q[1] = q[0]
    w = fitted_ml()
    mass = np.asarray(w["field_ml"]).sum(-1)
    f = rng.normal(size=(1, 7, 8)) * 0.2
    r = rng.uniform(-0.1, 0.9, size=(1, 7))
    L = np.linalg.cholesky(trajectory(f, r))
    private = local_fraction(L, mass)
    check_repeat(L[0], mass, private[0])
    for eps in (0, 1e-12):
        q[1, 0] += eps
        kernel = combine(atoms(matrices(g, q), np.arange(len(g)) < 20), w)
        full = dense(np.repeat(L, 2, axis=0), kernel["field_ml"])
        np.testing.assert_allclose(np.diag(full), 1.0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            1 - np.diag(full[:7, 7:]), private[0], atol=1e-9, rtol=0
        )
    L0 = np.linalg.cholesky(trajectory(f, r, local=True))
    raw = dense(np.repeat(L0, 2, axis=0), features=np.repeat(f, 2, axis=0))
    np.testing.assert_allclose(np.diag(raw[:7, 7:]), (f[0] ** 2).sum(1))
    with pytest.raises(ValueError):
        local_fraction(L, mass + 1)


def test_differences_and_missingness():
    y = np.array([[7, 1, 4], [20, 22, np.nan], [12, np.nan, 16]], float)
    mu = np.arange(9).reshape(3, 3).astype(float)
    sd = np.full_like(mu, 5.0)
    i, j = np.triu_indices(3, 1)
    ok = np.isfinite(y[:, i] + y[:, j])
    rho = np.full(ok.shape, 0.8)
    v = moments(y, mu, sd, rho, i, j, ok)
    dy = np.array([6, 3, -3, -2, -4])
    dm = np.array([-1, -2, -1, -1, -2])
    np.testing.assert_allclose(v["observed"], (dy @ dy) / 10)
    np.testing.assert_allclose(v["residual"], np.mean((dy - dm) ** 2) / 2)
    np.testing.assert_allclose(v["predicted"], np.mean(dm**2) / 2 + 5)
    np.testing.assert_allclose(v["ratio"], v["error_rmse"] / np.sqrt(10))
