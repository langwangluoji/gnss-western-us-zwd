"""Local responses to three noise models and coherent input perturbations."""

import numpy as np
from scipy.special import j0
from scipy.spatial.distance import cdist

LEAD = (0, 6)
NOISE = ("absolute", "independent", "offset")
METRICS = ("total", "r50_km", "r90_km", "within100", "effective")
COMPONENTS = ("real", "imaginary", "power", "deviation_squared")
SCALE = ("additive", "layer")
ALIGN = ("aligned", "reversed")
# Zero codes for infinite wavelength or period respectively.
WAVE = (50, 100, 200, 400, 800, 1600, 3200, 0)
MOVING = (200, 400, 800, 1600)
PERIOD = (12, 24, 72, 0)


def frequency(lengths):
    return np.asarray([2 * np.pi / t if t else 0.0 for t in lengths])


def geometry(g, q):
    g, q = g.astype(float), q.astype(float)
    xy = g[None, :, :2] - q[:, None, :2]
    dh = 3 * (q[:, None, 2] - g[None, :, 2])
    scale = np.stack([np.ones_like(dh), np.exp(np.clip(dh / 2.2, -1.0, 1.0))], 1)
    return xy * 1000.0, scale


def radii(weight, d):
    if np.any(weight < 0):
        raise ValueError("Nonnegative weights required")
    total = weight.sum(-1)
    if total.min() <= 0.0:
        raise ValueError("Empty response")
    p = weight / total[..., None]
    seq = np.argsort(d, axis=-1)
    x = np.take_along_axis(d, seq, -1)
    ordered = np.take_along_axis(p, seq, -1)
    c = np.cumsum(ordered, axis=-1)

    def cutoff(level):
        j = (c < level).sum(-1)
        return np.take_along_axis(x, j[..., None], -1)[..., 0]

    return np.stack(
        [
            total,
            cutoff(0.5),
            cutoff(0.9),
            (p * (d <= 100)).sum(-1),
            1.0 / (p * p).sum(-1),
        ],
        -1,
    )


def noise(j, xy):
    d = np.linalg.norm(xy, axis=-1)[:, None]
    weights = (np.abs(j).sum(-1), (j * j).sum(-1), j.sum(-1) ** 2)
    return np.stack([radii(a, d) for a in weights], 2)


def response(mean, power):
    if (power + 1.0e-8 < np.abs(mean) ** 2).any():
        raise ArithmeticError("Negative phase variance")
    err2 = np.maximum(1 - 2 * mean.real + power, 0.0)
    return np.stack([mean.real, mean.imag, power, err2], -1)


def angular(g):
    d = 1000 * cdist(g[:, :2].astype(float), g[:, :2].astype(float))
    return j0(frequency(WAVE)[:, None, None] * d)


def isotropic(j, xy, scale, mat):
    """Age zero is the last column of j. Return [case,lead,lift,period,wave,metric]."""
    _, _, n, t = j.shape
    dist = np.linalg.norm(xy, axis=-1)
    mean_matrix = j0(dist[:, None, :] * frequency(WAVE)[None, :, None])
    temporal = np.exp(1j * np.arange(t - 1, -1, -1)[:, None] * frequency(PERIOD))
    proj = (j @ temporal).swapaxes(-1, -2)
    proj *= np.exp(1j * np.asarray(LEAD)[:, None] * frequency(PERIOD))[None, :, :, None]
    proj = proj[:, :, None] * scale[:, None, :, None, :]
    a = np.einsum("blspr,bwr->blspw", proj, mean_matrix)
    z = proj.reshape(-1, n)
    p = np.column_stack(
        [
            (((z.real @ kernel) * z.real).sum(1) + ((z.imag @ kernel) * z.imag).sum(1))
            for kernel in mat
        ]
    )
    return response(a, p.reshape(a.shape))


def wave_vectors(v):
    speed = np.linalg.norm(v, axis=-1)
    if speed.min() <= 1.0e-8:
        raise ValueError("Propagation direction undefined")
    w = frequency(MOVING)
    k = (
        v[:, None, None, :]
        / speed[:, None, None, None]
        * np.array([1.0, -1.0])[None, None, :, None]
        * w[None, :, None, None]
    )
    return k, speed[:, None] * w


def moving(j, xy, scale, v):
    k, omega = wave_vectors(v)
    z = np.exp(1j * omega[:, :, None] * np.arange(j.shape[-1] - 1, -1, -1))
    temp = np.einsum("blra,bwa->blwr", j, z)
    space = np.exp(1j * np.einsum("bri,bwsi->bwsr", xy, k))
    out = np.einsum("blwr,bwsr,ber->blews", temp, space, scale)
    out *= np.exp(1j * np.asarray(LEAD)[:, None] * omega[:, None, :])[
        :, :, None, :, None
    ]
    return response(out, np.abs(out) ** 2)


def compute(j, g, q, v, mat):
    assert j.ndim == 4 and j.shape[1:3] == (2, len(g))
    assert len(j) == len(q) == len(v)
    assert np.isfinite(j).all()
    xy, scale = geometry(g, q)
    signed = j.sum((-1, -2))
    profile = noise(j, xy)
    iso = isotropic(j, xy, scale, mat)
    aligned = moving(j, xy, scale, v)
    np.testing.assert_allclose(iso[:, :, 0, -1, -1, 0], signed, rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(iso[:, :, 0, -1, -1, 2], signed**2, rtol=0, atol=1.0e-9)
    return dict(signed=signed, profile=profile, isotropic=iso, aligned=aligned)
