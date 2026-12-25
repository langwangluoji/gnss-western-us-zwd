"""Independent small-matrix checks for identities used in the manuscript."""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
from dependence import kernel, conditional, simplex
from field_law import dense, pair, score_parts, mean_variance, laws, summary_score
from innovations import trajectory, standardized
from likelihood import matrices, atoms, combine, PANEL, check


def random_panel(n=8, h=7):
    gen = np.random.default_rng(1752)
    f = gen.normal(size=(n, h, 16))
    f *= np.sqrt(0.9 / (1 + (f * f).sum(-1, keepdims=True)))
    r = 0.97 * gen.random((n, h))
    y = gen.normal(size=(n, h))
    mu = gen.normal(size=(n, h))
    s = 1 + gen.random((n, h)) * 10
    A = gen.normal(size=(h, n, n))
    K = A @ A.transpose(0, 2, 1) + 0.2 * np.eye(n)
    diag = K.diagonal(axis1=-2, axis2=-1) ** 0.5
    K = K / diag[..., None] / diag[:, None, :]
    name = [
        "stationary",
        "conditioned",
        "mixture",
        "innovation",
        "stationary_innovation",
    ]
    matrices = {k: K for k in name}
    return y, mu, s, f, r, laws(f, r, matrices, 0.7, (f[::-1], r[::-1]))


def verify():
    y, mu, s, f, r, reps = random_panel()
    n, h = y.shape
    seek = trajectory(f, r)
    shift = np.random.default_rng(321).permutation(n)
    result = []
    for name, rep in reps.items():
        R = dense(*rep)
        # Brute force calculation with a general symmetric eigensolver and LU determinant.
        eig = np.linalg.eigvalsh(R).min()
        assert eig > 0
        np.testing.assert_allclose(np.diag(R), 1, atol=3.0e-14)
        if name in (
            "innovation",
            "neural",
            "sites",
            "stationary_innovation",
            "fixed_geometry",
        ):
            for i in range(n):
                np.testing.assert_allclose(
                    R[i * h : (i + 1) * h, i * h : (i + 1) * h], seek[i], atol=1.0e-12
                )
        C = s.reshape(-1, 1) * R * s.reshape(1, -1)
        error = (y - mu).ravel()
        lhs = score_parts(y, mu, s, *rep)
        rhs = (
            np.array(
                [
                    -multivariate_normal.logpdf(error, cov=C),
                    0.5 * np.linalg.slogdet(C)[1],
                    error @ np.linalg.solve(C, error),
                ]
            )
            / y.size
        )
        np.testing.assert_allclose(lhs, rhs, atol=1.0e-11, rtol=1.0e-11)
        avg = np.tile(np.eye(h), (1, n)) / n
        np.testing.assert_allclose(
            mean_variance(s, *rep), np.diag(avg @ C @ avg.T), atol=1.0e-12
        )
        permuted = tuple(
            x if x is None else x[:, shift][:, :, shift] if i == 1 else x[shift]
            for i, x in enumerate(rep)
        )
        np.testing.assert_allclose(
            score_parts(y[shift], mu[shift], s[shift], *permuted), lhs, atol=1.0e-12
        )
        a, b = np.indices((n, n)).reshape(2, -1)
        for j, k in ((0, 6), (0, 0), (6, 6), (2, 4)):
            corr = pair(*[rep[0], a, j, b, k], *rep[1:])
            np.testing.assert_allclose(corr, R[h * a + j, h * b + k], atol=1.0e-13)
        result.append((name, float(eig), float(np.abs(lhs - rhs).max())))
    return result


def test_woodbury_whitening_and_permutation():
    assert len(verify()) == 12


def test_likelihood_derivative_and_preserved_trajectories():
    gen = np.random.default_rng(431)
    data = []
    for n in (10, 14, 27):
        inputs = gen.normal(size=(n + 17, 8)) * 0.16
        ks = atoms(matrices(inputs[n:], inputs[:n]), gen.uniform(size=17) > 0.2)
        coeff = {k: np.zeros((7, 8)) for k in PANEL}
        for k, ix in PANEL.items():
            coeff[k][:, list(ix)] = gen.dirichlet(np.ones(len(ix)), 7) * 0.99
        corr = combine(ks, coeff)
        y, mu, s, f, r, reps = random_panel(n)
        complete = laws(
            f,
            r,
            dict(
                **corr,
                **{
                    k: reps[k][1]
                    for k in (
                        "stationary",
                        "conditioned",
                        "mixture",
                        "innovation",
                        "stationary_innovation",
                    )
                },
            ),
            0.7,
        )
        for k in PANEL:
            ref = trajectory(f, r)
            np.testing.assert_allclose(
                corr[k].diagonal(axis1=1, axis2=2), 1, atol=1e-13
            )
            assert np.linalg.eigvalsh(corr[k]).min() > 0.00999999
            full = dense(*complete[k])
            for i in range(n):
                np.testing.assert_allclose(
                    full[7 * i : 7 * i + 7, 7 * i : 7 * i + 7], ref[i], atol=1e-12
                )
            exact = (
                -multivariate_normal.logpdf(
                    (y - mu).ravel(), cov=full * np.outer(s.ravel(), s.ravel())
                )
                / y.size
            )
            np.testing.assert_allclose(
                score_parts(y, mu, s, *complete[k])[0], exact, atol=1e-11
            )
        ks[:, np.arange(n), np.arange(n)] = 0
        data.append((ks.reshape(8, -1), gen.normal(size=(n, 7, 2))))
    assert check(data) < 1e-7


def test_chronological_block():
    y, mu, s, f, r, rep = random_panel()
    lower = rep["sites"][0]
    err = y - mu
    u = standardized(err, s, lower)
    np.testing.assert_allclose((lower @ u[..., None])[..., 0], err / s, atol=1.0e-12)
    err[:, 3] = np.nan
    v = standardized(err, s, lower)
    np.testing.assert_allclose(v[:, :3], u[:, :3])
    assert np.isnan(v[:, 3:]).all()


def test_conditional_matrix():
    gen = np.random.default_rng(179)
    x = gen.normal(size=(23, 8)) * 0.1
    cov = kernel(x, x, 150.0, 2.5)
    for mask in (np.arange(13) < 0, np.arange(13) > 5, np.arange(13) >= 0):
        ii = np.flatnonzero(mask)
        c = cov[:10, :10]
        ref = cov[:10, 10 + ii]
        A = (
            c
            - ref
            @ np.linalg.inv(cov[np.ix_(10 + ii, 10 + ii)] + 0.05 * np.eye(len(ii)))
            @ ref.T
        )
        std = np.sqrt(np.diag(A))
        np.testing.assert_allclose(
            conditional(c, cov[:10, 10:], cov[10:, 10:], mask),
            A / np.outer(std, std),
            atol=1.0e-13,
        )


def test_constrained_fit():
    rng = np.random.default_rng(777)
    for _ in range(20):
        A = rng.normal(size=(99, 3))
        y = rng.normal(size=99) + A @ rng.normal(size=3)
        norm, rhs = A.T @ A / 99, A.T @ y / 99
        sol, loss = simplex(norm, rhs, [0, 1, 2])
        ans = minimize(
            lambda x: x @ norm @ x - 2 * x @ rhs,
            np.zeros(3),
            method="SLSQP",
            bounds=[(0, 0.99)] * 3,
            constraints={"type": "ineq", "fun": lambda x: 0.99 - x.sum()},
            options={"ftol": 1.0e-12},
        )
        assert ans.success and abs(ans.fun - loss) < 1.0e-9
        assert sol.min() >= 0 and sol.sum() <= 0.99000001


def test_pair_moment():
    sa, sb = np.array([2.0]), np.array([3.0])
    ans = summary_score(
        np.array([1.0]),
        np.array([1.0]),
        np.array([0.5]),
        sa,
        sb,
        np.array([5.0]),
        np.array([4.0]),
    )
    assert ans["gamma"][0] == 0.5 * (16 + 4 + 9 - 6)
    assert ans["vs2"][0] == 4.0
    assert (
        abs(
            ans["nll"][0] + multivariate_normal.logpdf([2.0, 3.0], cov=[[4, 3], [3, 9]])
        )
        < 1.0e-12
    )


if __name__ == "__main__":
    test_pair_moment()
    test_conditional_matrix()
    test_constrained_fit()
    test_chronological_block()
    for row in verify():
        print(*row)
