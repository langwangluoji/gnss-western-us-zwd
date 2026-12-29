"""Independent population and network checks. CPU only."""

import numpy as np
import pytest
import torch
from scipy.special import roots_hermitenorm
from cubic import average_law, interaction, improvement, rectangle, shifted
from pair_read import design, MASKS, matrices, pairs
from motion import MotionRead, evidence, expand
from world import draw, reports


def integrate(cs, bs, w, v):
    z, weight = roots_hermitenorm(4)
    g = np.stack(np.meshgrid(z, z, z), axis=-1).reshape(-1, 3)
    p = np.prod(
        np.stack(np.meshgrid(weight, weight, weight), axis=-1).reshape(-1, 3), axis=-1
    )
    p = np.tile(p / (2 * p.sum()), 2)
    obs = [g @ np.linalg.cholesky(c).T for c in cs]
    y = np.vstack(obs)
    x = np.vstack(
        [r @ np.linalg.solve(c, b.T) for r, c, b in zip(obs, cs, bs, strict=True)]
    )
    u = y * (np.sum((y @ w) * y, axis=1)[:, None])

    def residual(a, d):
        coef = np.linalg.lstsq(
            np.sqrt(p)[:, None] * d, np.sqrt(p)[:, None] * a, rcond=None
        )[0]
        return a - d @ coef

    def mse(r):
        return p @ np.mean(r * r, axis=1)

    e = residual(x, y)
    a = residual(u, y)
    e0 = mse(e)
    fixed = a @ v.T
    coef = (p @ np.mean(fixed * e, axis=1)) / mse(fixed)
    return (
        (e.T * p) @ a,
        (a.T * p) @ a,
        e0,
        e0 - mse(residual(x, np.hstack([y, u]))),
        e0 - mse(e - coef * fixed),
    )


def test_integrated_projection():
    rng = np.random.default_rng(31465)
    for _ in range(8):
        cs = [r @ r.T + np.eye(3) for r in rng.normal(size=(2, 3, 3))]
        bs = rng.normal(size=(2, 2, 3))
        z = rng.normal(size=(3, 3))
        w = z + z.T
        v = rng.normal(size=(2, 3))
        j0, n0, t0, free0, fixed0 = integrate(cs, bs, w, v)
        _, a, t = average_law(cs, bs)
        j, n = interaction(cs, a, w)
        np.testing.assert_allclose(j, j0, atol=1e-10)
        np.testing.assert_allclose(n, n0, atol=1e-9)
        np.testing.assert_allclose(
            [t, *improvement(j, n, v)], [t0, free0, fixed0], atol=1e-10
        )
        j2, n2 = interaction(cs, a, -2.5 * w)
        np.testing.assert_allclose(improvement(j2, n2, -v), [free0, fixed0], atol=1e-10)


def test_sign_blind_gate_and_gaussian_null():
    rho, d = 0.5, 0.4
    cs = [np.array([[1, s * rho], [s * rho, 1]]) for s in (1, -1)]
    bs = [np.array([[s * d, 0]]) for s in (1, -1)]
    for c, b in zip(cs, bs, strict=True):
        assert np.linalg.eigvalsh(np.block([[c, b.T], [b, np.eye(1)]])).min() > 0
    w = np.diag([1.0, 0.0])
    c, a, _ = average_law(cs, bs)
    assert np.trace(w @ (cs[0] - cs[1])) == 0
    j, n = interaction(cs, a, w)
    np.testing.assert_allclose(j, [[0, 2 * d * rho]])
    np.testing.assert_allclose(n, np.diag([6.0, 2 + 8 * rho * rho - 4 * rho**4]))
    gain = 4 * d * d * rho * rho / (2 + 8 * rho * rho - 4 * rho**4)
    np.testing.assert_allclose(improvement(j, n, np.array([[0, 1]])), [gain, gain])
    np.testing.assert_allclose(improvement(j, n, np.array([[1, 0]])), [gain, 0])
    _, a, _ = average_law((c, c), [np.ones_like(bs[0])] * 2)
    j, n = interaction((c, c), a, w)
    np.testing.assert_allclose(improvement(j, n, np.ones_like(j)), [0, 0])


@pytest.mark.parametrize("mask", MASKS)
def test_gate_and_value_operators(mask):
    torch.set_num_threads(1)
    g = design(1820, "open", mask)
    b = draw(g, [37910], 6)
    y = reports(g, b.obs)
    x = torch.tensor(b.obs, dtype=torch.float64)
    xy = torch.tensor(g.xy).expand(len(x), -1, -1)
    for fn, w in [(pairs, matrices(g).sum(0)), (evidence, rectangle(g))]:
        np.testing.assert_allclose(
            fn(x, xy)[:, 0].sum(-1).numpy(), np.sum(y * (y @ w), axis=1), atol=1e-10
        )
    q = torch.tensor(g.q).expand(len(x), -1, -1)
    inputs = expand(x, xy, q, None)
    reader = MotionRead("signed", 1).double()
    reader.capture = True
    with torch.no_grad():
        reader.projection[1].fill_(1)
        reader(*inputs[:4], torch.zeros(len(x), 8, 7))
    for h in (0, 6):
        np.testing.assert_allclose(
            45 * reader.unit[:, :, 0, h].numpy(), y @ shifted(g, h).T, atol=1e-7
        )
