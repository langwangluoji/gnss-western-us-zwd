"""Synthetic network checks. No private observations or CUDA required."""
import numpy as np
import torch as t
from background_models import (Calendar, Feature, Residual, residual_batch,
                               START, lookup, make)
from reuse import original


def case(delta=0.):
    t.set_num_threads(1)
    t.manual_seed(127)
    pos = t.randn(74, 8) * .22
    pos[:, 2] = t.linspace(0., .85, 74)
    field = 75 + t.arange(20)[:, None].float() + t.arange(74)[None, :] / 2
    cal = Calendar(pos, field + delta, np.arange(480) // 24, "cpu")
    g, q = pos[None, :68], pos[None, 68:]
    active = (t.arange(68) < 66)[None]
    hour = t.tensor([24 * 16 + 22 + START])
    bg = lookup(cal, g, hour, t.arange(-336, 1))
    x = bg + t.randint(-20, 21, bg.shape)
    x[:,0,-4:] = t.nan
    x[:,5,:] = t.nan
    own = t.full((1,6,168), t.nan)
    return cal, (x,g,q,active,hour,own)


def test_feature_and_grad():
    cal, args = case()
    net = Feature(cal)
    old = original.Experiment("111")
    old.load_state_dict({k:net.state_dict()[k] for k in old.state_dict()})
    out = net(*args)
    t.testing.assert_close(out, old(*args), atol=0, rtol=0)
    out[0].square().mean().backward()
    for m in [*net.long.history_inputs, net.recent_input, net.query_input]:
        assert m.weight.grad.isfinite().all() and m.weight.grad.abs().sum() > 0
    # Valid-time query climate changes at 00 UTC, including across the two issues.
    c = net.query_background
    assert t.equal(c[:,:,0], c[:,:,1]) and (c[:,:,2] > c[:,:,1]).all()
    with t.no_grad():
        net.query_input.weight.fill_(.03)
        assert not t.equal(out[0], net(*args)[0])


def test_masks_causality_and_boundary():
    for tag in ("feature","residual"):
        cal, args = case()
        x,g,q,active,h,own = args
        net = make(tag, cal)
        with t.no_grad():
            if tag == "feature":
                for m in [*net.long.history_inputs, net.recent_input, net.query_input]:
                    m.weight.normal_(std=.04)
            out = net(*args)
            changed = x.masked_fill(~active[...,None], 900.)
            t.testing.assert_close(out, net(changed,g,q,active,h,t.randn_like(own)), atol=0, rtol=0)
            prior = net.prior
            changed[:,:,-1] += 17
            net(changed,g,q,active,h,own)
            t.testing.assert_close(prior, net.prior, atol=0, rtol=0)
            x[:,:,:169] = t.nan
            assert net(x,g,q,active,t.tensor([START+167]),own)[0].isfinite().all()


def test_residual_shift_and_restore():
    cal, args = case()
    shifted, changed = case(16.)
    net = Residual(cal)
    y = t.randn(1,6,7)
    y[:,0,0] = t.nan
    a, target = residual_batch(args, y, cal)
    b, target2 = residual_batch(changed, y + 16/45, shifted)
    t.testing.assert_close(target, target2, equal_nan=True)
    r, level, par = net(*a)
    aux = net.penalty
    prior = net.prior
    pred, lifted, params = net(*args)
    t.testing.assert_close(par, params)
    t.testing.assert_close(pred - y, r - target, equal_nan=True)
    t.testing.assert_close(lifted - y, level - target, equal_nan=True)
    net.calendar = shifted
    t.testing.assert_close(net(*b), (r, level, par), atol=0, rtol=0)
    t.testing.assert_close(net.penalty, aux, atol=0, rtol=0)
    t.testing.assert_close(net.prior, prior, atol=0, rtol=0)
    t.testing.assert_close(net(*changed)[0], pred + 16/45)


def test_zero_anomaly_lift():
    cal, args = case()
    x,g,q,active,h,own = args
    net = Residual(cal)
    x = lookup(cal, g, h, net.back)
    _, level, _ = net(x,g,q,active,h,own,"learn_residual")
    assert level.abs().max().item() == 0.
    level.sum().backward()
    assert all(p.grad.abs().max() == 0 for p in net.height.parameters())
