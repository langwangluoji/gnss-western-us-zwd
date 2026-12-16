from train import schedule, batch, arms, Router, t
from routing import Router as Previous

args, y = batch(*(a[0] for a in schedule(17, 8)))
x, g, q, m, i = args
for arm in arms:
    t.manual_seed(17)
    net = Router(arm).cuda()
    p = net(*args)[0]
    assert p.isfinite().all()
    p.square().mean().backward()
    if arm in ("mix", "globalmix"):
        assert net.mix[-1].bias.grad.norm() > 0
        t.manual_seed(17)
        ref = Previous("drift").cuda()
        t.testing.assert_close(
            net(*args, "diagonal")[0], ref(*args)[0], atol=2e-5, rtol=2e-5
        )
    if arm == "omit":
        t.testing.assert_close(p, net(*args, "nolag")[0])
    if arm == "nodeonly":
        t.testing.assert_close(p, net(*args, "shuffle")[0])
    with t.no_grad():
        assert net(x * float("nan"), g, q, m, i)[0].isfinite().all()
        t.testing.assert_close(
            net(x.masked_fill(~m[..., None], 10000.0), g, q, m, i)[0], p
        )
    print(arm, "ok")
