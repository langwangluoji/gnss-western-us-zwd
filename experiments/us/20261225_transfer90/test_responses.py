"""No hidden observations and exact relationships among the attention variants."""

import numpy as np
import pytest
import torch

from responses import EDGE, GRUS, SHORT, Early, Memory, base_coeff, edge_tensors, gather
from learn_data import HERE, inp, local
from neural import NCOL, HIST
from filters import pooled
from state import state


def examples():
    torch.manual_seed(42)
    x = torch.randn(7, NCOL)
    g = torch.randn(7, 24, 8)
    g[..., 2] = torch.rand(7, 24) * 3.0
    g[..., 4] = g[..., 3].abs()
    h = torch.randn(7, 24, 9)
    h[..., 0] = (torch.rand(7, 24) > 0.35).float()
    h[0, :, 0] = 0.0
    return x, g, h


def initialized(k):
    model = Early(k, np.random.default_rng(27).normal(size=(70, 7)).astype("f4")).eval()
    with torch.no_grad():
        model.pred.weight.normal_(std=0.07)
        if k in EDGE and k != "fixed":
            model.pool.score[-1].weight.normal_(std=0.1)
    return model


@pytest.mark.parametrize("k", SHORT)
def test_zero_anomaly(k):
    x, g, h = examples()
    x[:, :HIST] = 0.0
    h[..., 1:7] = 0.0
    out = initialized(k)(x, (g, h))
    assert out.shape == (7, 7) and out.abs().max() == 0


@pytest.mark.parametrize("k", sorted(EDGE))
def test_no_masked_gradient_and_permutation(k):
    x, g, h = examples()
    net = initialized(k)
    ix = torch.randperm(24)
    a = net(x, (g, h))
    b = net(x, (g[:, ix], h[:, ix]))
    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-6)
    raw = h.detach().requires_grad_()
    v, weights = net.pool(x, g, raw, debug=True)
    torch.testing.assert_close(
        weights.sum(1), (h[:, :, 0] > 0).any(1).float()[:, None].expand(-1, 4)
    )
    assert not v[0].any()
    v.sum().backward()
    assert raw.grad[h[:, :, 0] == 0].abs().max() == 0.0


def test_station_changes_are_matched():
    x, g, h = examples()
    for k in ["adaptive_daily", "no_prev", "adaptive_radial"]:
        net = initialized(k)
        a = net(x, (g, h))
        u = x.clone()
        d = g.clone()
        f = h.clone()
        if k == "adaptive_daily":
            u[:, 140:196] += 87
            f[..., 2:6] += 4.0
            f[..., 7] += 5.0
        elif k == "no_prev":
            u[:, 14:28] -= 3.0
            f[..., 6] += 4.0
            f[..., 8] = 0.9
        else:
            d[..., :2] *= -1.0
            u[:, 6:14] += 2.0
            for j in range(10, 14):
                u[:, 14 * j + 6 : 14 * (j + 1)] -= 4.0
        torch.testing.assert_close(net(u, (d, f)), a, atol=0.0, rtol=0.0)


def test_trainable_maps_at_initialization():
    x, g, h = examples()
    w = np.ones((70, 7), "f4")
    a = Early("aggregate", w)(x)
    for k in ["fixed", "adaptive", "location"]:
        net = Early(k, w)
        torch.testing.assert_close(a, net(x, (g, h)), rtol=0.0, atol=0.0)
    A = np.eye(70)
    b = np.ones((70, 7))
    assert not base_coeff(A, b, "adaptive_daily")[14:].any()
    assert not base_coeff(A, b, "adaptive_radial")[6:14].any()


needed = HERE.parents[2] / "artifacts/ground_field_v2/horizon90/moments/2010.npz"


@pytest.mark.skipif(not needed.is_file(), reason="Local development data")
def test_retrain_mask():
    x, _, _ = examples()
    stats = pooled([2010])
    for tag in GRUS:
        net = Memory(tag, stats).eval()
        assert sum(v.numel() for v in net.parameters()) == 19738
        a = net(x)
        z = x.clone()
        z[:, 6 * 14 : 10 * 14] += 99
        if tag == "gru":
            assert (a - net(z)).abs().max() > 1.0e-4
        else:
            torch.testing.assert_close(a, net(z), rtol=0.0, atol=0.0)


@pytest.mark.skipif(not needed.is_file(), reason="Local development data")
def test_truncate_observations():
    f, z, h, r, q, _ = inp("cas", 2015, 1)
    o = f["orig"][:67]
    a = local(f, z, h, r, q)
    g = state(z[: o[-1] + 1], h[: o[-1] + 1], r, q, o, int(o[0]))
    b = local(g, z[: o[-1] + 1], h[: o[-1] + 1], r, q)
    for k in ("values", "coords", "ids"):
        ref = a[k][: len(o)] if k == "values" else a[k]
        np.testing.assert_allclose(ref, b[k], rtol=1e-6, atol=1e-6)
    ids = np.array([[0, 1], [20, 2], [66, 0]])
    edge = edge_tensors(b, "cpu")
    coords, obs = gather(edge, torch.from_numpy(ids))
    np.testing.assert_allclose(coords, b["coords"][ids[:, 1]])
    np.testing.assert_allclose(obs, b["values"][ids[:, 0, None], b["ids"][ids[:, 1]]])
