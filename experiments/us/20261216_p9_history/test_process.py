from probtrain import *
from dynamics import temporal, local
from probscore import pair

args, y = batch(*(a[0] for a in schedule(17, 6)))
for kind in arms:
    t.manual_seed(17)
    net = Process("h168", kind).cuda()
    p, _, params = net(*args)
    loss = risk(p, params, y, args[2])
    loss.backward()
    assert all(t.isfinite(a.grad).all() for a in net.head.params.parameters())
    s, r, f = [x[0, :3].detach().double().cpu() for x in params]
    fs = f.flatten(0, 1)
    C = fs @ fs.T
    for i in range(3):
        for j in range(7):
            for k in range(7):
                C[i * 7 + j, i * 7 + k] += (
                    local(f[i, j])
                    * local(f[i, k])
                    * r[i, min(j, k) + 1 : max(j, k) + 1].prod()
                )
    sd = s.flatten()
    C = C * sd[:, None] * sd[None]
    assert t.linalg.eigvalsh(C).min() > 0
    t.testing.assert_close(C.diag(), sd**2)
    t.testing.assert_close(C[0, 6] / sd[0] / sd[6], temporal(r, f, 6)[0, 0])
    b = C[[0, 6]][:, [0, 6]]
    x = t.tensor([3.0, -7.0], dtype=t.double)
    expected = -t.distributions.MultivariateNormal(x * 0, b).log_prob(x)
    actual = pair(*x, sd[0], sd[6], temporal(r, f, 6)[0, 0])[0]
    t.testing.assert_close(actual, expected)
    print(kind, float(loss.detach()), "ok")
