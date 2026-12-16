"""Data and intervention invariants on actual fitting samples."""

from run import *
from routing import Router

t.manual_seed(17)
args, y = batch(*(a[0] for a in schedule(17, 10)))
x, g0, q, m, i = args
for arm in (
    "late",
    "lstm",
    "gru",
    "flow",
    "physical",
    "smooth",
    "adaptive",
    "fixed",
    "drift",
    "balance",
    "damp",
):
    net = (
        Field(arm)
        if arm in ("late", "lstm", "gru", "flow", "physical", "smooth")
        else Router(arm)
    ).cuda()
    p, r, v = net(*args)
    objective(p, r, y, q, arm).backward()
    assert all(a.grad is not None and a.grad.isfinite().all() for a in net.parameters())
    assert v.norm(dim=-1).max() <= 65.001
    with t.no_grad():

        def same(u, w):
            t.testing.assert_close(u, w, atol=1e-4, rtol=1e-4)

        same(p, net(x.masked_fill(~m[..., None], 9999), g0, q, m, i)[0])
        perm = t.randperm(x.shape[1], device=x.device)
        same(p, net(x[:, perm], g0[:, perm], q, m[:, perm], i)[0])
        assert net(x * float("nan"), g0, q, m, i)[0].isfinite().all()
        flip = net(*args, "flip")[0]
        same(p[..., 0], flip[..., 0])
        assert bool((p - flip).abs().max() > 1e-5) == net.flow
        if arm == "fixed":
            same(p, net(*args, "static")[0])
        print(arm, "ok")
