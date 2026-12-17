"""Causal hourly spatial estimates as differentiable memory. No target observations."""

import sys, time, hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
previous = here.parent / "20261217_v48_joint"
sys.path.insert(0, str(previous))
import joint
from joint import (
    obs,
    tr,
    t,
    np,
    root,
    sp,
    extra,
    ev,
    gpu,
    nn,
    mlp,
    links,
    gather,
    normalize,
)

out = root / "v49_memory"
out.mkdir(exist_ok=True)
arms = ["one", "series", "field", "coupled"]


class Model(joint.Model):
    def __init__(self, arm):
        super().__init__("joint" if arm == "coupled" else "temporal")
        self.variant = arm
        self.kernel = mlp(12, 32, 2)
        self.token = mlp(12, 48, 32)
        self.readout = nn.Linear(32, 32)
        self.query_mem = nn.Linear(312, 32)
        self.project = nn.Linear(32, 312, bias=False)
        self.register_buffer(
            "bounds",
            t.tensor(
                [0, 1, 2, 3, 4, 5, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120, 144, 168]
            ),
        )
        self.head.register_forward_pre_hook(self.merge)
        self.test = ""

    def reconstruct(self, x, g, q, active):
        # Time-independent geometry. Each column uses only that hour's observations.
        idx, e, v, xy = links(g, q, active, 24)
        h = self.kernel(t.cat([e, q[:, :, None].expand(-1, -1, 24, -1)], -1))
        r = xy.norm(dim=-1)
        score = -1.35 * t.log1p((r / 30) ** 2) - e[..., 2].abs() + 2 * h[..., 0].tanh()
        a = normalize(score, v)
        z = gather(x[..., -169:], idx)
        ok = z.isfinite()
        lifted = (
            z.nan_to_num()
            * ((0.5 + 0.25 * h[..., 1].tanh()) * e[..., 2])
            .clamp(-1, 1)
            .exp()[..., None]
        )
        vals = ((lifted - 80) / 45) * ok
        # Center, east/west, north/south. Contrasts cancel a spatially constant field.
        u = e[..., 0]
        w = e[..., 1]
        kernels = t.stack([a, a * (1 + u), a * (1 - u), a * (1 + w), a * (1 - w)], -2)
        mass = kernels @ ok.float()
        mean = (kernels @ vals) / mass.clamp_min(1e-6)
        z0 = mean[..., 0, :]
        support = mass[..., 0, :]
        var = (
            (a.unsqueeze(-2) @ vals.square()).squeeze(-2) / support.clamp_min(1e-6)
            - z0.square()
        ).clamp_min(0)
        dx, dy = mean[..., 1, :] - mean[..., 2, :], mean[..., 3, :] - mean[..., 4, :]
        return z0, support, (var + 1e-5).sqrt(), dx, dy

    def predict(self, x, g, q, active, i):
        z, n, s, dx, dy = self.reconstruct(x, g, q, active)
        self.now = z[..., -1], n[..., -1] > 0
        self.sequence = z[..., :-1]

        # Nonoverlapping bins, newest first. No present hour in memory.
        def past(a):
            return a[..., :-1].flip(-1)

        valid = past(n) > 0

        def total(a):
            return (
                nn.functional.pad((a * valid).cumsum(-1), (1, 0))
                .index_select(-1, self.bounds)
                .diff(dim=-1)
            )

        count = total(t.ones_like(past(z)))

        def avg(a):
            return total(past(a)) / count.clamp_min(1)

        center = avg(z)
        spread = (avg(z.square()) - center.square()).clamp_min(0)
        east, north = avg(dx), avg(dy)
        if self.variant in ["one", "series"] or self.test == "isotropic":
            east, north = east * 0, north * 0
        if self.test == "reverse":
            east, north = -east, -north
        age = self.bounds[1:].float().log() / 5
        coverage = count / self.bounds.diff()
        raw = t.stack(
            [
                center,
                spread,
                avg(s),
                avg(n),
                east,
                north,
                coverage,
                age.expand_as(center),
            ],
            -1,
        )
        geo = q[:, :, None, 2:6].expand(-1, -1, len(age), -1)
        self.mem = self.token(t.cat([raw, geo], -1))
        self.valid = count > 0
        if self.variant == "one" or self.test == "one":
            self.valid = self.valid & (self.bounds[1:] == 1)
        if self.test == "off":
            self.valid = self.valid & False
        return super().predict(x, g, q, active, i)

    def merge(self, module, args):
        f = args[0]
        scores = (self.query_mem(f) @ self.mem.transpose(-1, -2)) / 32**0.5
        self.att = normalize(scores, self.valid[:, :, None, :])
        return (f + 0.3 * self.project(self.att @ self.readout(self.mem)),)


def auxiliary(net, y):
    # Train the same hourly estimator at t only, with labels outside forward.
    p, ok = net.now
    valid = ok & y[..., 0].isfinite()
    return (
        (p - y[..., 0].nan_to_num()).square() * valid
    ).sum() / valid.sum().clamp_min(1)


original = tr.composite


def factory(arm):
    net = Model(arm)

    def loss(p, params, y, q):
        return original(p, params, y, q) + 4 * auxiliary(net, y)

    tr.composite = loss
    return net


def check():
    args, y = obs.batch(*(a[0] for a in tr.schedule(17, 8)))
    for arm in arms:
        t.manual_seed(17)
        net = Model(arm).cuda()
        p, _, par = net(*args)
        (
            p.square().mean()
            + 0.035 * original(p, par, y, args[2])
            + 0.14 * auxiliary(net, y)
            + 0.35 * net.penalty
        ).backward()
        assert all(
            t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
        )
        for layer in [
            net.kernel[-1],
            net.token[-1],
            net.project,
            net.long.qkv,
            net.head.params[-1],
        ]:
            assert layer.weight.grad.abs().sum() > 0
        with t.no_grad():
            seq = net.sequence
            p2, _, par2 = net(*args[:-1], t.randn_like(args[-1]))
            for a, b in zip((p, *par), (p2, *par2)):
                t.testing.assert_close(a, b)
            x = args[0].clone()
            x[..., -1] += 80
            net(x, *args[1:])
            t.testing.assert_close(net.sequence, seq)
            x[..., -48:] += 60
            net(x, *args[1:])
            t.testing.assert_close(net.sequence[..., :-47], seq[..., :-47])
            print("passed", arm, flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1] == "run":
        tr.Memory = factory
        tr.out = out
        tag = out / "wrapper"
        sig = hashlib.sha256(
            Path(__file__).read_bytes()
            + (previous / "joint.py").read_bytes()
            + (here.parent / "20261216_v45_temporal/encoders.py").read_bytes()
        ).hexdigest()
        if tag.exists():
            assert tag.read_text() == sig
        tag.write_text(sig)
        plans = {s: tr.schedule(s, 26000) for s in [17, 42]}
        for arm in arms:
            for seed in [17, 42]:
                folder = out / f"{arm}_{seed}"
                if not (folder / "done").exists():
                    start = time.monotonic()
                    tr.train(seed, arm, plans[seed])
                    (folder / "seconds").write_text(str(time.monotonic() - start))
                dest = folder / "dense"
                dest.mkdir(exist_ok=True)
                if not (dest / "errors.npz").exists():
                    net = Model(arm).cuda().eval()
                    net.load_state_dict(
                        t.load(
                            folder / "final.pt", map_location="cpu", weights_only=True
                        )
                    )
                    sp["layouts"].update(extra)
                    ev.layouts = list(extra)
                    try:
                        e = ev.assess(net, dest)
                    finally:
                        ev.layouts = tr.layouts
                    assert np.all(
                        np.isfinite(e)
                        == np.isfinite(np.load(folder / "errors.npz")["errors"][0])
                    )
                    np.savez(
                        dest / "tmp.npz", errors=e, origins=tr.orig, layouts=list(extra)
                    )
                    (dest / "tmp.npz").replace(dest / "errors.npz")
                    del net
                t.cuda.empty_cache()
