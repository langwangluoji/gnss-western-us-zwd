from train import *
from inputs import read_history

t.manual_seed(42)
x, g, q, m, i = batch(*(a[0] for a in schedule(17, 6)))[0]
assert (
    read_history(t.tensor([[[167]]], device="cuda"), t.tensor([[[0]]], device="cuda"))[
        ..., :168
    ]
    .isnan()
    .all()
)
for arm in arms:
    net = Memory(arm).cuda()
    p, _, (s, r, f) = net(x, g, q, m, i)
    assert t.isfinite(p).all()
    p.square().mean().backward()
    if arm in ["lag", "adaptive", "flowlag"]:
        assert net.gate[-1].weight.grad.norm() > 0
    if arm == "flowlag":
        assert net.wind[-1].weight.grad.norm() > 0
    assert (f.square().sum(-1) < 0.901).all()
    with t.no_grad():
        xx = x.clone()
        xx[..., : -net.cap] = 12345.0
        xx[~m] = 12345.0
        t.testing.assert_close(net(xx, g, q, m, i)[0], p)
        assert net(x * float("nan"), g, q, m, i)[0].isfinite().all()
        perm = t.randperm(x.shape[1], device="cuda")
        t.testing.assert_close(
            net(x[:, perm], g[:, perm], q, m[:, perm], i)[0],
            p,
            atol=0.0001,
            rtol=0.0001,
        )
    print(arm, "ok")
