import numpy as np
import torch
from gnss_field.ground_field.v32 import ScaleGraph, forecast
from research.ground_field_v2.v32_prepare import summarize


def case():
    torch.manual_seed(177)
    x = torch.randn(2, 12, 11, 3, 2)
    x[..., 1] = 1
    g = torch.randn(12, 8) * 0.1
    edge = torch.rand(12, 12, 3)
    edge[..., 2] = 1
    return (
        x,
        g,
        g[:5].clone(),
        edge,
        torch.tensor([415200, 415201]),
        torch.tensor([0, 6]),
    )


def test_causal_bins():
    x = np.arange(800 * 3, dtype=float).reshape(800, 1, 3)
    x[719, 0, 1] = np.nan
    a = summarize(x, np.array([719]))
    x[720:] = 1e8
    np.testing.assert_array_equal(a, summarize(x, np.array([719])))
    assert a.shape == (1, 1, 11, 3, 2)
    assert a[0, 0, 0, 1, 1] == 0 and a[0, 0, 0, 0, 1] == 1


def test_permutations_and_duplicates():
    x, g, q, d, t, h = case()
    m = ScaleGraph("full")
    p = m(x, g, q, d, t, h)
    ix = torch.randperm(len(g))
    torch.testing.assert_close(p, m(x[:, ix], g[ix], q, d[ix][:, ix], t, h))
    sel = [3, 1, 3]
    torch.testing.assert_close(p[:, sel], m(x, g, q[sel], d, t, h))
    f = forecast(m, x, g, q, d, t, [6, 0, 6])
    torch.testing.assert_close(f[..., 0], f[..., 2])
    torch.testing.assert_close(f[0, :, 1], p[0])


def test_no_obs_and_single_station():
    x, g, q, d, t, h = case()
    x.zero_()
    x[1, 0, 0, 0, 1] = 1
    m = ScaleGraph("full")
    y, b, r, w = m(x, g, q, d, t, h, True)
    assert torch.isfinite(y).all() and w[0].sum() == 0 and w[1].sum() == 1
    torch.testing.assert_close(y, b + r)
    y.sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )


def test_switches_and_masked_terrain():
    x, g, q, d, t, h = case()
    m = ScaleGraph("split")
    y = m(x, g, q, d, t, h)
    z = x.clone()
    z[..., 1:, 0] += 15
    torch.testing.assert_close(y, m(z, g, q, d * 0, t, h))
    m = ScaleGraph("full")
    d[..., 2] = 0
    torch.testing.assert_close(m(x, g, q, d, t, h), m(x, g, q, d * 0, t, h))
    assert not torch.allclose(m(x, g, q, d, t, h), m(z, g, q, d, t, h))


def test_gradients_reach_all_four_modules():
    x, g, q, d, t, h = case()
    m = ScaleGraph("full")
    m(x, g, q, d, t, h).square().mean().backward()
    for layer in [m.region, m.local, m.edge, m.tp[0], m.tp[1], m.select, m.message]:
        assert sum(p.grad.abs().sum() for p in layer.parameters()) > 0
