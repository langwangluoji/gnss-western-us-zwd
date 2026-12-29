"""Check the analytic certificate independently of any fitted model."""
import numpy as np
from spectral import bounds


def test_single_receiver():
    for k, r in enumerate(bounds(np.eye(4), np.eye(4), [4], (0,1,2,3,4), .2)):
        np.testing.assert_allclose([r["necessary"], r["feasible"]],
                                   (4-k)/4/1.04, atol=1e-12)
        np.testing.assert_allclose(r["full"], 1-1/1.04)


def test_given_the_other_station():
    rng = np.random.default_rng(71)
    a = rng.normal(size=(8, 9))
    b = rng.normal(size=(4, 9))
    # One compressed station plus an unrestricted 1-dimensional station.
    results = bounds(a, b, [7, 1], (1,2,3,4))
    residual = np.eye(9) - a[7:].T @ a[7:] / (4 + np.sum(a[7:]**2))
    y = a[:7] @ residual @ a[:7].T + 4 * np.eye(7)
    c = a[:7] @ residual @ b.T
    spectrum = np.linalg.eigvalsh(c.T @ np.linalg.solve(y, c))[::-1]
    for row in results:
        np.testing.assert_allclose(row["necessary"], spectrum[row["K"]:].sum()/4,
                                   atol=1e-12)


def test_redundancy_and_static_case():
    # A repeated *copy* does not reduce risk, repeated measurements do.
    for n in [1, 4]:
        y = np.ones((n,1))
        row = bounds(y, np.ones((2,1)), [n], (1,), .2)[0]
        assert abs(row["feasible"]) < 1e-12
        np.testing.assert_allclose(row["full"], .04/(n+.04))
        cov = 1.04 * np.ones((n,n))
        np.testing.assert_allclose(1 - np.linalg.pinv(cov).sum(), 1 - 1/1.04)
