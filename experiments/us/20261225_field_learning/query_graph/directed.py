"""Mask edges involving unobserved graph nodes before normalizing the transition."""

from pathlib import Path
import sys
import torch as t

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent / "inductive_kriging"))
from schedule_ig import ROOT, WORK, SEEDS, METHODS, N, digest, read
from diffusion_model import (
    training,
    proximity,
    units,
    transition,
    Reconstruction,
    estimator,
)

LOCAL = WORK / "query_graph"
KM = 200
MODES = {
    "separate": (True, True),
    "no_feedback": (False, True),
    "no_cross": (True, False),
}


def restrict(raw, m, drop_cross, drop_feedback):
    """P[i,j] transfers information from source j to receiver i."""
    if not (drop_cross or drop_feedback):
        return raw
    a = raw.clone()
    if drop_cross:
        a[..., m:, m:] = 0
        # Self affinities in the original RBF kernel are exactly one.
        a[..., m:, m:].diagonal(dim1=-2, dim2=-1).fill_(1.0)
    if drop_feedback:
        a[..., :m, m:] = 0
    return a


def predict(model, ref, x, g, q, scale, method, mode):
    pts = t.cat((g, q), dim=1)
    live = ref & x.isfinite().any(-1)
    m = g.size(1)
    mask = t.cat((live, t.ones_like(q[..., 0], dtype=t.bool)), dim=1)
    unknown = x.new_zeros(len(x), q.size(1), x.size(-1))
    z = t.cat((x.nan_to_num() * live[..., None], unknown), dim=1)
    k = restrict(proximity(pts, scale), m, *MODES.get(mode, (False, False)))
    P = transition(k, mask)
    c = units(pts, method)
    out = model(z * c[..., None], P)
    return out, out[:, m:, -1] / c[:, m:]


def train_step(net, z, valid, m, graph, height, mode):
    a = restrict(graph, m, *MODES[mode])
    return training(net, z, valid, m, a, height)


def selftest():
    t.manual_seed(888)
    points = t.randn(2, 27, 8, dtype=t.float64) * 0.1
    x = t.rand(2, 27, 24, dtype=t.float64) * 129
    n = 14
    x[1, :4] = float("nan")
    x[0, 4, :8] = float("nan")
    mask = t.ones((2, 27), dtype=t.bool)
    mask[0, 6] = False
    sel = t.tensor([6, 2, 8, 0, 1])
    for method in METHODS:
        model = Reconstruction().double()
        args = (model, mask[:, :n], x[:, :n], points[:, :n])
        q = points[:, n:]
        ref = estimator(*args, q, KM, method)
        t.testing.assert_close(
            predict(*args, q, KM, method, "original"), ref, rtol=0, atol=0
        )
        for mode in MODES:
            cost, recon, _ = train_step(
                model, x, mask, n, proximity(points, KM), units(points, method), mode
            )
            pred, y = predict(*args, q, KM, method, mode)
            t.testing.assert_close(pred, recon, rtol=0, atol=0)
            contaminated = x.clone()
            contaminated[:, n:] = 453.0
            changed, new, _ = train_step(
                model,
                contaminated,
                mask,
                n,
                proximity(points, KM),
                units(points, method),
                mode,
            )
            t.testing.assert_close(new, pred, rtol=0, atol=0)
            assert cost < changed
            cost.backward()
            assert all(t.isfinite(v.grad).all() for v in model.parameters())
            model.zero_grad()
            part, subset = predict(*args, q[:, sel], KM, method, mode)
            gap = float((subset - y[:, sel]).abs().max().detach())
            if mode == "separate":
                assert gap < 1e-10
                t.testing.assert_close(pred[:, :n], part[:, :n], rtol=1e-10, atol=1e-10)
            else:
                assert gap > 1.0e-6
            print(method, mode, gap, flush=True)


if __name__ == "__main__":
    selftest()
