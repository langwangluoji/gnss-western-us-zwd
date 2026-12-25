"""Numerical checks of the undirected second-order network on CPU."""

import numpy as np
import torch as t
from schedule_ig import plan
from diffusion_model import (
    Reconstruction,
    transition,
    proximity,
    units,
    training,
    estimator,
    LENGTH,
)


def main():
    t.manual_seed(525)
    g = t.randn(3, 14, 8, dtype=t.float64) * 0.07
    x = t.rand(3, 14, LENGTH, dtype=t.float64) * 200
    q = g[:, 10:]
    m = t.ones(g.shape[:2], dtype=t.bool)
    x[:, 4, :] = float("nan")
    x[:, 2, :3] = float("nan")
    m[:, 6] = False
    for k in ("lift", "raw"):
        model = Reconstruction().double()
        a = units(g, k)
        w = proximity(g, 100)
        score, p, keep = training(model, x, m, 10, w, a)
        score.backward()
        assert all(t.isfinite(u.grad).all() for u in model.parameters())
        full, at = estimator(model, m[:, :10], x[:, :10], g[:, :10], q, 100, k)
        t.testing.assert_close(full, p)
        different = x.clone()
        different[:, 6, :] = 700
        different[:, 10:, :] = 620
        cost, p2, valid = training(model, different, m, 10, w, a)
        t.testing.assert_close(p, p2)
        assert cost > score
        assert not keep[:, 4].any() and not keep[:, 6].any()
        order = t.randperm(10)
        reordered = t.randperm(4)
        _, b = estimator(
            model, m[:, order], x[:, order], g[:, order], q[:, reordered], 100, k
        )
        t.testing.assert_close(at[:, reordered], b, atol=1.0e-9, rtol=1.0e-10)
        x0 = (x.nan_to_num() * a[..., None]) * m[..., None]
        x0[:, 10:] = 0
        P = transition(w, m & x.isfinite().any(-1))
        inds = np.flatnonzero(m[0].numpy() & x[0].isfinite().any(-1).numpy())
        v = x0[0].numpy()[inds]
        kernel = P[0].numpy()[inds][:, inds]

        def layer(X, L):
            h = np.column_stack(
                [X, kernel @ X, (2 * kernel @ kernel - np.eye(len(kernel))) @ X]
            )
            return (
                h @ L.linear.weight.detach().numpy().T + L.linear.bias.detach().numpy()
            )

        hidden = np.maximum(layer(v, model.start), 0)
        hidden = hidden + np.maximum(layer(hidden, model.mid), 0)
        expected = layer(hidden, model.end)
        np.testing.assert_allclose(expected, p[0, inds].detach().numpy(), atol=1.0e-12)
    for seed in (17, 42):
        c, m, q, ts, d = plan(seed, 32)
        assert m.dtype == bool and q.shape[-1] == 64 and len(ts) == 32
    print("CPU IGNNK checks passed", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
