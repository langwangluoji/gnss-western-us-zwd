"""Exercise the graph, training gradient and field sampler on synthetic data, on CPU.

From the repository root use
    python -B experiments/us/20261225_field_learning/walkthrough.py

No GNSS archives, internet access or checkpoints are needed. The default
weights are random. The numerical outputs demonstrate interfaces only.
"""

import argparse
import json
import numpy as np
import torch as t

from domain import HERE
from inductive import net
from assess_law import BASE, build, fitted_ml
from field_law import dense, laws, score_parts
from field_draws import colour


def synthetic(seed=3128):
    """Create 96 reference records and 12 query geometries for one nominal hour."""
    rng = np.random.default_rng(seed)

    def geometry(n):
        # Projected x,y in 1000 km. Ellipsoidal height in 3 km. Terrain
        # derivatives times ten, relief/500 m, height offset in km, coast/500 km.
        x, y = rng.uniform(-0.25, 0.25, (2, n))
        h = 0.15 + 0.04 * np.cos(24 * x) * np.sin(12 * y) + 0.45 * x
        dx = 0.03 * np.cos(24 * x)
        dy = -0.02 * np.sin(12 * y)
        relief = rng.uniform(0.10, 0.30, n)
        offset = rng.normal(0, 0.025, n)
        coast = (x + 0.25) * 2
        return np.stack([x, y, h, dx, dy, relief, offset, coast], -1).astype("f4")

    def toy_field(geo, lead):
        x, y, z = geo.T[:3, :, None]
        return (115 + 30 * np.cos(12 * x - 5 * y - 0.08 * lead)) * np.exp(-3 * z / 2.2)

    ref, query = geometry(96), geometry(12)
    x = toy_field(ref, np.arange(-336, 1)) + rng.normal(0, 3, (96, 337))
    x[rng.random(x.shape) < 0.08] = np.nan
    x[0:9, -8:] = np.nan
    x[-4:] = np.nan
    active = np.ones(len(ref), dtype=bool)
    active[-4:] = False
    y = toy_field(query, np.arange(7)) + rng.normal(0, 3, (12, 7))
    return (
        t.from_numpy(x.astype("f4"))[None],
        t.from_numpy(ref)[None],
        t.from_numpy(query)[None],
        t.from_numpy(active)[None],
        t.tensor([417600], dtype=t.long),
    ), y


def forward(model, args):
    """Inputs end at the issue bin. No observation at a query is supplied."""
    x, g, q, active, clock = args
    with t.no_grad():
        mean, _, (s, r, f) = model(x, g, q, active, clock)
    mm = mean * 45 + 80
    p, s, r, f = (v[0].double().numpy() for v in (mm, s, r, f))
    if p.shape != (q.shape[1], 7) or s.min() <= 0:
        raise ArithmeticError("Invalid lead panel")
    # Use public 2019 covariance coefficients to illustrate the construction.
    # They were fitted on trained forecasts, not on the random network.
    s *= np.asarray(BASE["scale"])
    mask = (active & t.isfinite(x[:, :, -1])).numpy()
    spatial = build(g[0].double().numpy(), q[0].double().numpy(), mask, fitted_ml())(0)
    field = laws(f, r, spatial, BASE["temporal_1"])
    return p, s, field


def backward(model, args, y):
    """One gradient calculation with synthetic supervision. No optimiser step."""
    model.zero_grad(set_to_none=True)
    p, transport, params = model(*args)
    target = t.tensor((y - 80) / 45, dtype=p.dtype)[None]
    q = args[2]
    spatial = net.objective(p, transport, target, q, "111")
    pairs = net.composite(p, params, target, q)
    loss = spatial + 0.035 * pairs + 0.35 * model.penalty
    loss.backward()
    grads = [v.grad.detach() for v in model.parameters() if v.grad is not None]
    norm = t.sqrt(sum(g.square().sum() for g in grads)).item()
    if not np.isfinite(norm) or not norm > 0:
        raise ArithmeticError("Invalid gradient")
    model.zero_grad(set_to_none=True)
    return norm


def run(local_fit=None):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    t.set_num_threads(1)
    t.manual_seed(1125)
    args, y = synthetic()
    if local_fit is None:
        model = net.Experiment("111").eval()
        provenance = "random initialization"
    else:
        # Only the author's archived, hash-verified weights. Still toy inputs.
        from predict import load

        model, provenance = load("continued", local_fit, "cpu")
    n = sum(v.numel() for v in model.parameters())
    assert n == 471883
    grad = backward(model, args, y)
    p, s, law = forward(model, args)
    f = law["field_ml"]
    rho = dense(*f)
    cov = s.ravel()[:, None] * rho * s.ravel()
    lo = np.linalg.eigvalsh(rho).min()
    assert lo > 0
    dist = score_parts(y, p, s, *f)[0]
    # A direct solve is convenient here because there are only 84 outputs.
    a = np.linalg.cholesky(cov)
    z = np.linalg.solve(a, (y - p).ravel())
    oracle = 0.5 * np.log(2 * np.pi) + (np.log(np.diag(a)).sum() + 0.5 * z @ z) / y.size
    np.testing.assert_allclose(dist, oracle, rtol=1.0e-11, atol=1.0e-11)
    site = dense(*law["sites"])
    for i in range(len(p)):
        k = slice(i * 7, (i + 1) * 7)
        np.testing.assert_allclose(rho[k, k], site[k, k], atol=1.0e-12)
    # Recompute only selected queries, in a new order, without changing inputs.
    sel = np.array([9, 1, 7, 0])
    x, g, q, active, clock = args
    pm, sm, sub = forward(model, (x, g, q[:, sel], active, clock))
    indices = (sel[:, None] * 7 + np.arange(7)).ravel()
    np.testing.assert_allclose(p[sel], pm, atol=0.0002, rtol=0)
    np.testing.assert_allclose(s[sel], sm, atol=0.0002, rtol=0)
    np.testing.assert_allclose(
        rho[np.ix_(indices, indices)], dense(*sub["field_ml"]), rtol=0, atol=2.0e-5
    )
    # For every lead, correlate the innovations across stations. The site
    # Cholesky factors then mix the seven innovations over time at each site.
    lower, spatial, _ = f
    white = np.random.default_rng(118).normal(size=(7, len(p), 3))
    mixed = np.linalg.cholesky(spatial) @ white
    fields = p[..., None] + s[..., None] * colour(mixed, lower)
    assert fields.shape == (*y.shape, 3) and np.isfinite(fields).all()
    return {
        "experiment": "Synthetic data only. No performance estimate.",
        "source": HERE.name,
        "weights": provenance,
        "parameters": n,
        "gradient_norm": grad,
        "reference_history_shape": list(x.shape),
        "reference_geometry_shape": list(g.shape),
        "query_geometry_shape": list(q.shape),
        "mean_shape": list(p.shape),
        "space_time_correlation_shape": list(rho.shape),
        "draw_shape": list(fields.shape),
        "one_query_mean_mm": p[0].round(4).tolist(),
        "one_query_sd_mm": s[0].round(4).tolist(),
        "one_joint_draw_mm": fields[0, :, 0].round(4).tolist(),
        "minimum_correlation_eigenvalue": float(lo),
        "query_subset_max_difference_mm": float(np.abs(p[sel] - pm).max()),
        "joint_vs_dense_score_gap": float(abs(dist - oracle)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-fit", type=int, choices=(17, 42))
    print(json.dumps(run(parser.parse_args().local_fit), allow_nan=False, indent=2))
