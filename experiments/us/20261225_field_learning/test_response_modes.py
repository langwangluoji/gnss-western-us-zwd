"""Plane-wave checks with brute-force angles, spatial averaging and exact delays."""

import numpy as np

import response_modes as m


def test_quadrature():
    rng = np.random.default_rng(4966)
    g = rng.uniform(-0.22, 0.22, (9, 8))
    q = rng.uniform(-0.25, 0.25, (2, 8))
    j = rng.normal(size=(2, 2, len(g), 15)) / 12.0
    v = rng.normal(size=(2, 2)) * 14
    values = m.compute(j, g, q, v, m.angular(g))
    xy, scale = m.geometry(g, q)
    ang = np.arange(1024) * np.pi / 512
    direction = np.stack((np.cos(ang), np.sin(ang)), 1)
    ages = np.arange(j.shape[-1] - 1, -1, -1)
    for i in range(len(q)):
        for t, lead in enumerate(m.LEAD):
            for h in range(2):
                for u, w in enumerate(m.frequency(m.PERIOD)):
                    z = np.sum(
                        j[i, t] * np.exp(1j * (lead + ages[None, :]) * w), axis=-1
                    )
                    for k, omega in enumerate(m.frequency(m.WAVE)):
                        a = (z * scale[i, h]) @ np.exp(
                            1j * (xy[i] @ direction.T) * omega
                        )
                        expected = [
                            a.real.mean(),
                            a.imag.mean(),
                            np.mean(np.abs(a) ** 2),
                            np.mean(np.abs(a - 1) ** 2),
                        ]
                        np.testing.assert_allclose(
                            values["isotropic"][i, t, h, u, k],
                            expected,
                            atol=2e-12,
                            rtol=0,
                        )
                for k, r in enumerate(m.frequency(m.MOVING)):
                    for d, sign in enumerate((1.0, -1.0)):
                        phase = sign * (xy[i] @ v[i])[:, None] / np.linalg.norm(v[i])
                        phase = phase + np.linalg.norm(v[i]) * (ages[None, :] + lead)
                        a = np.sum(
                            j[i, t] * scale[i, h, :, None] * np.exp(1j * r * phase)
                        )
                        np.testing.assert_allclose(
                            values["aligned"][i, t, h, k, d],
                            [a.real, a.imag, abs(a) ** 2, abs(a - 1) ** 2],
                            atol=1.0e-12,
                        )


def test_ideally_translated_read():
    g = np.zeros((2, 8))
    g[1, 0] = -0.120
    q = g[:1]
    # The wave moving east reaches the query in six hours from 120 km west.
    j = np.zeros((1, 2, 2, 13))
    j[0, 0, 0, -1] = j[0, 1, 1, -1] = 1.0
    a = m.compute(j, g, q, np.array([[20.0, 0.0]]), m.angular(g))
    np.testing.assert_allclose(a["aligned"][0, :, :, :, 0, 0], 1.0, atol=1.0e-12)
    assert np.max(a["aligned"][0, 1, 0, :, 1, -1]) > 1.0
    np.testing.assert_allclose(a["profile"][0, 1, :, 1:3], 120.0, atol=1.0e-12)


def test_noise_and_cancellation():
    j = np.zeros((1, 2, 2, 5))
    j[:, :, 0, -1] = 0.8
    j[:, :, 1, -1] = 0.65
    j[:, :, 1, -2] = -0.65
    x = np.array([[[10.0, 0.0], [500.0, 0.0]]])
    p = m.noise(j, x)
    np.testing.assert_allclose(p[0, 0, :, 0], [2.1, 0.8**2 + 2 * 0.65**2, 0.8**2])
    np.testing.assert_allclose(p[0, 0, :, 1], [500.0, 500.0, 10.0])


def test_inverse_height_reference():
    rng = np.random.default_rng(889)
    g = rng.uniform(-1, 1, size=(5, 8))
    q = rng.uniform(-1, 1, size=(3, 8))
    lift = np.exp(np.clip((g[None, :, 2] - q[:, None, 2]) * 3.0 / 2.2, -1.0, 1.0))
    j = (lift * rng.dirichlet(np.ones(5), 3))[:, None, :, None] * np.ones((1, 2, 1, 1))
    y = m.compute(j, g, q, rng.normal(size=(3, 2)), m.angular(g))
    np.testing.assert_allclose(y["isotropic"][:, :, 1, -1, -1, 0], 1.0, atol=1.0e-12)
