from train import *
from scale import Router

args, y = batch(*(a[0] for a in schedule(17, 10)))
x, g, q, m, i = args
for arm in arms + ["h168"]:
    t.manual_seed(17)
    net = History(arm).cuda()
    pred = net(*args)[0]
    pred.square().mean().backward()
    assert all(a.grad is not None and a.grad.isfinite().all() for a in net.parameters())
    with t.no_grad():
        xx = x.clone()
        xx[:, :, : -net.length] = 999
        if arm == "currentnet":
            xx = t.where(
                x[:, :, -1:].isfinite(),
                x,
                xx.masked_fill(t.arange(168, device="cuda") < 167, 777),
            )
        t.testing.assert_close(net(xx, g, q, m, i)[0], pred)
        if arm == "h168":
            t.manual_seed(17)
            t.testing.assert_close(pred, Router("omit").cuda()(*args)[0])
        assert net(x * float("nan"), g, q, m, i)[0].isfinite().all()
        print(arm, "ok")
