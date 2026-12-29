"""Check gated projections against direct integration over the common reports."""

import numpy as np
from scipy.special import roots_hermitenorm, expit
from conditional_filter import context_moments, projections, positive_gain, design
from cubic import right
from response_geometry import residual


def direct(cs, bs, ts):
    # Two-dimensional tensor product on each component, no Fourier transform.
    u, w = roots_hermitenorm(128)
    x = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    weights = np.outer(w, w).ravel() / (4 * np.pi)
    l1, l2 = [right(b, c) for c, b in zip(cs, bs, strict=True)]
    r1, r2 = ts[0] - l1 @ bs[0].T, ts[1] - l2 @ bs[1].T
    v = np.zeros((3, len(r1), len(r1)))
    for c in cs:
        y = x @ np.linalg.cholesky(c).T
        a, b = [
            -0.5 * (np.linalg.slogdet(s)[1] + (y * np.linalg.solve(s, y.T).T).sum(1))
            for s in cs
        ]
        p = expit(a - b)
        d = y @ (l1 - l2).T
        for j in range(3):
            scale = weights * (2 * p - 1) ** j
            v[j] += (
                (scale @ p) * r1
                + (scale @ (1 - p)) * r2
                + (d.T * (scale * p * (1 - p))) @ d
            )
    return v


def inputs():
    cs = (
        np.array([[1.1, 0.15], [0.15, 0.83]]),
        np.array([[0.94, -0.11], [-0.11, 1.29]]),
    )
    bs = (
        np.array([[0.16, 0.17], [-0.15, 0.2], [0.3, 0.03]]),
        np.array([[0.24, -0.1], [0.04, 0.15], [-0.19, 0.23]]),
    )
    ts = (
        np.array([[1.0, -0.3, 0.2], [-0.3, 1.0, 0.01], [0.2, 0.01, 1.0]]),
        np.array([[1.4, 0.18, 0.16], [0.18, 1.3, 0.2], [0.16, 0.2, 1.0]]),
    )
    return cs, bs, ts


def test_fourier_gate_moments_and_relabeling():
    cs, bs, ts = inputs()
    v, lin, err = context_moments(cs, bs, ts)
    np.testing.assert_allclose(v, direct(cs, bs, ts), atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(v[0], residual(cs, bs, ts), atol=1e-11)
    assert err < 1e-11
    other, l2, _ = context_moments(cs[::-1], bs[::-1], ts[::-1])
    np.testing.assert_allclose(other, [v[0], -v[1], v[2]], atol=1e-11)
    np.testing.assert_allclose(l2, lin, atol=1e-11)
    a, _ = projections(v, lin, np.zeros((1, 1)))
    b, _ = projections(other, l2, np.zeros((1, 1)))
    np.testing.assert_allclose(a["gated"], b["gated"], atol=1e-11)


def test_gaussian_and_perpendicular_line():
    cs, bs, ts = inputs()
    v, lin, _ = context_moments(*[(x[0], x[0]) for x in (cs, bs, ts)])
    np.testing.assert_allclose(v[1:], 0, atol=1e-11)
    r = v[0]
    full = r[:1, :1] - right(r[:1, 1:], r[1:, 1:]) @ r[1:, :1]
    stats, _ = projections(v, lin, full)
    for name in ("fixed", "gated", "full_response", "nested"):
        np.testing.assert_allclose(stats[name], stats["information"], atol=1e-11)
    for z in design(200, "line", "spread"):
        assert abs(z["gap_gated"]) < 1e-10 and abs(z["gap_fixed"]) < 1e-10


def test_nonnegative_diagonal_solution():
    c = np.diag([3.0, 4.0, 2.0])
    b = np.array([[1.0, -2.0, 0.5], [0.3, 0.1, -0.2]])
    pos, err = positive_gain(b, c)
    expected = np.maximum(b, 0) ** 2 / np.diag(c)
    np.testing.assert_allclose(pos.diagonal(), expected.sum(1), atol=1e-11)
    assert err < 1e-11
