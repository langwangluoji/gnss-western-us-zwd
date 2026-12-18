from flow56 import *

a, y = obs.batch(*(x[0] for x in tr.schedule(17, 8)))
with t.no_grad():
    b = Model("control", 17).cuda()(*a)[0]
net = Model("mobile", 17).cuda()
p = net(*a)[0]
t.testing.assert_close(p, b)
p.mean().backward()
assert net.exchange.mix[-1].weight.grad.norm() > 0
nn.init.normal_(net.exchange.mix[-1].weight, std=0.03)
with t.no_grad():
    p = net(*a)[0]
    t.testing.assert_close(p, net(*a[:-1], t.randn_like(a[-1]))[0])
    prev = net.prior[0].clone()
    x = a[0].clone()
    x[..., -1] += 10
    net(x, *a[1:])
    t.testing.assert_close(prev, net.prior[0])
print(p.shape, t.cuda.mem_get_info(), net.exchange.displacement.mean())
