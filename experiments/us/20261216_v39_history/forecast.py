"""Generate correlated trajectories and inspect selected covariance submatrices.
Inputs: mean in mm [station,7], sigma in mm, AR parameter and shared factors.
"""

import torch as t
import sys
from pathlib import Path

for directory in ("20261215_v37_dynamics", "20261216_v38_scale"):
    sys.path.append(str(Path(__file__).resolve().parent.parent / directory))
from dynamics import local


def sample(mean, params, n, seed=42):
    s, r, f = params
    assert mean.shape == s.shape == r.shape == f.shape[:-1] and mean.ndim == 2
    gen = t.Generator(device=mean.device).manual_seed(seed)

    def noise(*shape):
        return t.randn(n, *shape, generator=gen, dtype=mean.dtype, device=mean.device)

    common = noise(f.shape[-1])
    eps = noise(*s.shape)
    state = [eps[:, :, 0]]
    for h in range(1, s.shape[-1]):
        a = r[:, h]
        state.append(a * state[-1] + (1 - a * a).sqrt() * eps[:, :, h])
    return mean + s * (
        t.einsum("nr,itr->nit", common, f) + local(f) * t.stack(state, -1)
    )


def covariance(params, points):
    s, r, f = params
    i, h = t.as_tensor(points, device=s.device).T
    z = f[i, h]
    a = local(z)
    C = z @ z.T
    l, u = h[:, None], h[None, :]
    ar = t.ones_like(C)
    for j in range(1, 7):
        between = (t.minimum(l, u) < j) & (j <= t.maximum(l, u))
        ar = ar * t.where(between, r[i, j, None], 1.0)
    sd = s[i, h]
    return (
        (C + ar * (i[:, None] == i[None, :]) * a[:, None] * a[None, :])
        * sd[:, None]
        * sd[None, :]
    )


def ellipse(params, points):
    """95% Gaussian semiaxes in mm, columns of eigenvectors are axis directions."""
    assert len(points) == 2
    lam, vec = t.linalg.eigh(covariance(params, points))
    return (lam.flip(0) * 5.991465).sqrt(), vec.flip(1)


if __name__ == "__main__":
    from probtrain import out, Process, batch, schedule
    from run import orig, layouts, sp, z, g, d, past, hours, gpu
    import numpy as np
    import json

    path = out / "joint_17"
    config = t.load(path / "last.pt", map_location="cpu", weights_only=True)
    net = Process(config["variant"], "joint").cuda().eval()
    net.load_state_dict(t.load(path / "best.pt", map_location="cpu", weights_only=True))
    with t.no_grad():
        ids = gpu(sp["layouts"][layouts[1]])
        h = gpu(orig[:1])
        x = z[h[:, None, None] - int(hours[0]) + past, ids[:, None]]
        p, _, params = net(
            x, g[ids][None], d[None], t.ones_like(x[:, :, 0], dtype=t.bool), h
        )
        mean = p[0].cpu() * 45 + 80
        params = tuple(v[0].cpu() for v in params)
        draws = sample(mean, params, 2000)
        points = [(0, 0), (0, 6), (1, 6)]
        cov = covariance(params, points)
        axes, rotation = ellipse(params, points[:2])
        small = tuple(v[:2].double() for v in params)
        check = sample(mean[:2].double(), small, 100000)
        emp = t.cov(t.stack([check[:, i, j] for i, j in points]))
        err = (emp - cov).norm() / cov.norm()
        assert err < 0.025
        np.savez_compressed(
            out / "example.npz",
            mean=mean.numpy(),
            sigma=params[0].numpy(),
            rho=params[1].numpy(),
            factor=params[2].numpy(),
            draws=draws.numpy(),
            origin=orig[0],
            layout=layouts[1],
        )
        print(
            json.dumps(
                dict(
                    relative_mc_error=float(err),
                    axes_mm=axes.tolist(),
                    cov_mm2=cov.tolist(),
                )
            )
        )
