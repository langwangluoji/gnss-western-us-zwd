"""Identity and covariance checks using artificial inputs."""

import numpy as np
import pytest
import spectral as spec
import local_direction as loc
from test_local_direction import example
from lead_order import determinant, directions, PairMix


def test_signed_case():
    x = np.array([[4, 4, 6, 6, 6, 6, 6], [100, 100, 100, 100, 100, 100, 102]])
    d, e = determinant(x, [0], [1])
    np.testing.assert_equal(d, [[2, 2]])
    np.testing.assert_equal(e, d)
    np.testing.assert_equal(determinant(x, [1], [0])[0], -d)
    np.testing.assert_equal(determinant(x[:, ::-1], [0], [1])[0], -d)
    np.testing.assert_equal(
        determinant(x * 3 + np.array([[20], [18]]), [0], [1])[0], d * 9
    )
    x[1] = x[0] * 17
    np.testing.assert_equal(determinant(x, [0], [1])[0], d * 0)
    with pytest.raises(ValueError):
        determinant(x[:, :-1], [0], [1])


def test_direction_exchange():
    v = np.tile(np.array([0.0, 1.0]), (5, 3, 2, 1))
    v[2] *= -1
    v[:, 2] = 0
    v[:, :, 1] *= -1
    i, j = [0, 1, 2], [1, 2, 0]
    u = np.tile([1.0, 0], (5, 1))
    d = np.array([[0.0, 1.0], [-1.0, 0], [1.0, -1.0]])
    k = [2, 3, 0, 4, 1]
    c = directions(i, j, d, v, u, k)
    np.testing.assert_allclose(directions(j, i, -d, v, u, k), -c)
    assert np.isfinite(c).all() and abs(c).max() <= 1
    np.testing.assert_array_equal(c[:, 0, 0], [1, 1, -1, 1, 1])
    np.testing.assert_equal(c[:, :, 0], -c[:, :, 1])
    np.testing.assert_equal(c[k, :, 0], c[:, :, 2])
    np.testing.assert_equal(c[0, 1, 3], 0.5)


@pytest.mark.parametrize("zero", [False, True])
def test_covariance_difference(zero):
    q, u, b, w, x, S = example()
    n = len(q)
    if zero:
        u = u * 0
    rng = np.random.default_rng(1187)
    dev = rng.normal(size=(n, 2)) * 8
    L = np.tril(rng.normal(size=(n, 7, 7))) * 10
    g = loc.components(q, w)
    state = -x * 0.11
    i, j = np.triu_indices(n, 1)
    ans = PairMix(g, i, j).apply(L, S, u, dev, state, x)
    np.testing.assert_allclose(
        PairMix(g, j, i).apply(L, S, u, dev, state, x), -ans, atol=2.0e-11
    )
    np.testing.assert_allclose(
        ans[..., 2] - ans[..., 3], ans[..., 3] - ans[..., 4], atol=1.0e-12
    )
    local = loc.local_blocks(S, g, u, loc.feature(dev))
    D = [
        spec.covariance(S, spec.basis(q, w), p)
        for p in (np.zeros((21, 3)), spec.lift(state, "state", u))
    ]
    D.extend(local.matrix(x, sign) for sign in [1, 0, -1])
    mat = np.zeros((n, 7, 7, n))
    for m in range(n):
        mat[m, :, :, m] = L[m]
    T = mat.reshape(n * 7, n * 7)
    ids = np.eye(7)
    for col, cov in enumerate(D):
        R = (T @ cov @ T.T).reshape(n, 7, n, 7)
        for s, k in enumerate((3, 2)):
            a = ids[k] - ids[0]
            b = ids[6] - ids[6 - k]
            ref = np.einsum("a,iajb,b->ij", a, R, b)
            np.testing.assert_allclose(
                ans[:, s, col], ((ref - ref.T) / 2)[i, j], atol=1.0e-11, rtol=1.0e-12
            )


def test_bound():
    rng = np.random.default_rng(147)
    x = rng.normal(size=(170, 5, 7))
    i, j = np.triu_indices(5, 1)
    a, b = determinant(x, i, j)
    assert np.all(abs(a) <= b)
    np.testing.assert_allclose(
        determinant(x + rng.normal(size=(170, 5, 1)), i, j)[0], a, atol=1.0e-14
    )
