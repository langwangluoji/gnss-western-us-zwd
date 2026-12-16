from train import *
from observations import station_history, gpu

a = t.arange(230, device="cuda").float().view(-1, 1)
pos = gpu(np.array([[[190]]]))
ids = gpu(np.array([[[0]]]))
own = station_history(a, pos, ids)
assert own[0, 0, -1] == 189 and own[0, 0, 0] == 22
a[190:] = 1e8
t.testing.assert_close(own, station_history(a, pos, ids))
assert station_history(a, pos - 190, ids).isnan().all()
args, y = batch(*(v[0] for v in schedule(17, 5)))
for arm in arms:
    t.manual_seed(17)
    model = Memory(arm).cuda()
    p, _, params = model(*args)
    (p.square().mean() + model.penalty + composite(p, params, y, args[2])).backward()
    assert all(
        t.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None
    )
    with t.no_grad():
        missing = model(*args[:-1], t.full_like(args[-1], float("nan")))[0]
        direct = model(*args, "direct")[0]
        t.testing.assert_close(p[..., 0], direct[..., 0])
        if arm == "blind":
            t.testing.assert_close(p, missing)
        else:
            assert (p - missing).abs().max() > 0.01
        if arm in ("blind", "direct"):
            t.testing.assert_close(p, direct)
        else:
            assert (p - direct).abs().max() > 0.001
        if arm == "lead":
            assert (
                model.weights[:, :, 0] - model.weights[:, :, 6]
            ).abs().max() > 0.0001
        assert missing.isfinite().all()
    print(arm, "ok")
