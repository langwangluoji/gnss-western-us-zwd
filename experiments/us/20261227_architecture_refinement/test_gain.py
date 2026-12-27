import torch as t
from gain import Increment, condition, objective
from test_direction import sample


def test_conditional_neural_matches_dense():
    t.manual_seed(3)
    f = t.randn(2, 8, 6, 16, dtype=t.double) / 9
    fr = t.randn(2, 21, 16, dtype=t.double) / 9
    s, sd = 1 + f[..., 0].abs(), 1 + fr[..., 0].abs()
    error = t.randn_like(sd)
    valid = error > -.5
    valid[1] = False
    gain = condition((s, f), (sd, fr), error, valid)
    ids = valid[0]
    u = fr[0, ids]
    mat = u @ u.T
    mat.fill_diagonal_(1.)
    expected = f[0] @ (u.T @ t.linalg.solve(mat, (error / sd)[0, ids]))
    t.testing.assert_close(gain[0], expected * s[0])
    assert not gain[1].count_nonzero()


def test_causal_update():
    x, g, q, active, h = sample()
    net = Increment()
    y = t.randn(2, q.size(1), 7)
    out = net(x, g, q, active, h)
    objective(out, y, q).backward()
    for m in [net.prior_head[-1][-1], net.local_gain[-1], net.long.qkv, net.route[-1]]:
        assert m.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    with t.no_grad():
        net.local_gain[-1].weight.normal_(0, .1)
        packet = net.cache(x[..., :-1], g, q, active, h)
        obs = x[..., -1]
        pred = net.assimilate(packet, obs)[0]
        assert (pred - packet[0][..., 1:]).abs().max() > .001
        t.testing.assert_close(net.assimilate(packet, obs.masked_fill(~active, 999))[0], pred)
        t.testing.assert_close(net.assimilate(packet, obs * t.nan)[0], packet[0][..., 1:])
        t.testing.assert_close(net.assimilate(packet, packet[4] * 45 + 80)[0],
                               packet[0][..., 1:], atol=2e-6, rtol=1e-5)
        x2 = x.clone()
        x2[..., -1] += 90.
        t.testing.assert_close(net(x2, g, q, active, h, y)[0], out[0], atol=0, rtol=0)
        perm = t.randperm(q.size(1))
        t.testing.assert_close(net(x, g, q[:, perm], active, h)[1], pred[:, perm])
