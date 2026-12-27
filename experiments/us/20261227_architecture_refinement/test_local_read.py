import pytest
import torch as t
from local_read import ARMS, LocalRead, local_terms
from test_direction import sample, original


def test_simultaneous():
    d = t.tensor([[0., 2., 25., 500.]])
    v = t.tensor([[False, True, True, True]])
    x = t.tensor([[90., 3., 1., 0.]])

    def terms(mask, lifted, contrast=True):
        return local_terms(d, mask, lifted, d * 0, d[:, 0], contrast)[0]

    assert terms(v, x) > 0
    assert terms(v, -x) < 0
    t.testing.assert_close(terms(v, x), terms(v, x + 5))
    assert terms(v, t.ones_like(x)).item() == 0
    for contrast in [True, False]:
        assert terms(v & (d < 10), x, contrast).item() == 0
        assert terms(~v & (d > 10), x, contrast).item() == 0
        t.testing.assert_close(terms(v, x, contrast), terms(v, x * v, contrast))


@pytest.mark.parametrize("tag", ARMS)
def test_local(tag):
    x, g, q, active, h = sample()
    t.manual_seed(42)
    ref = original.Experiment("111")
    t.manual_seed(42)
    net = LocalRead(tag)
    args = x, g, q, active, h
    result = net(*args)
    t.testing.assert_close(result, ref(*args), atol=0, rtol=0)
    result[0].square().mean().backward()
    assert net.gate_local.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    with t.no_grad():
        net.gate_local[0] = 0.4
        p = net(*args)[0]
        assert not t.equal(p, result[0])
        prior = net.prior[0]
        x2 = x.clone()
        x2[..., -1] = t.nan
        net(x2, g, q, active, h)
        assert not net.local[0].count_nonzero()
        t.testing.assert_close(net.prior[0], prior, rtol=0, atol=0)
        t.testing.assert_close(net(x.masked_fill(~active[..., None], 500.), g, q, active, h,
                                   t.randn(2, 5, 168))[0], p, atol=0, rtol=0)
        t.testing.assert_close(net(x, g, q[:, [0, 0, 1]], active, h)[0], p[:, [0, 0, 1]])
