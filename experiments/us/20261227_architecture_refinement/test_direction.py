import sys
from types import ModuleType

import pytest
import torch as t

from direction import Direction, ARMS, alignment, collect

original = ModuleType("original")
exec(compile(collect(), "<original>", "exec"), original.__dict__)
t.set_num_threads(1)


def sample():
    t.manual_seed(27)
    x = 80 + 25 * t.randn(2, 75, 337)
    x[t.rand_like(x) < 0.25] = t.nan
    g = t.randn(2, 75, 8) * 0.2
    q = t.randn(2, 5, 8) * 0.2
    mask = t.ones(2, 75, dtype=t.bool)
    mask[:, -6:] = False
    return x, g, q, mask, t.tensor([420000, 421000])


def test_alignment():
    xy = t.tensor([[1., 0.], [2., 0.], [-1., 0.], [0., 0.]])
    w = t.tensor([[0.5, 0.3, 0.2, 0.], [1., 0., 0., 0.]])
    r = alignment(xy, w)
    t.testing.assert_close(r, t.tensor([[0.1, 0.3, -0.8, 0.], [0., 1., -1., 0.]]))
    order = t.tensor([3, 2, 0, 1])
    t.testing.assert_close(alignment(xy[order].flip(-1), w[:, order]), r[:, order])
    assert not alignment(xy, w * 0).count_nonzero()


@pytest.mark.parametrize("tag", ARMS)
def test_forward(tag):
    x, g, q, active, hour = sample()
    t.manual_seed(17)
    ref = original.Experiment("111")
    t.manual_seed(17)
    model = Direction(tag)
    for k, v in ref.state_dict().items():
        t.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)
    inputs = x, g, q, active, hour
    out = model(*inputs)
    assert out[0].shape == (2, 5, 7)
    if tag != "fixed_bearing":
        t.testing.assert_close(out, ref(*inputs), rtol=0, atol=0)
        out[0].square().mean().backward()
        assert model.coefficients.grad.abs().sum() > 0
        assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
        with t.no_grad():
            model.coefficients[:, 0] = 0.4
    with t.no_grad():
        p = model(*inputs)[0]
        assert not t.equal(p, ref(*inputs)[0])
        prior = model.prior[0]
        changed = x.clone()
        changed[..., -1] += 80
        model(changed, g, q, active, hour)
        t.testing.assert_close(model.prior[0], prior, atol=0, rtol=0)
        contaminated = x.masked_fill(~active[..., None], 999.0)
        t.testing.assert_close(model(contaminated, g, q, active, hour,
                                     t.randn(2, 5, 168))[0], p, atol=0, rtol=0)
        ix = [1, 1, 0, 4, 2]
        t.testing.assert_close(model(x, g, q[:, ix], active, hour)[0], p[:, ix])
        perm = t.randperm(x.shape[1])
        t.testing.assert_close(model(x[:, perm], g[:, perm], q, active[:, perm], hour)[0],
                               p, atol=2e-6, rtol=1e-5)
        for n in [0, 1]:
            slots = active.clone()
            slots[:, n:] = False
            assert model(x, g, q, slots, hour)[0].isfinite().all()
