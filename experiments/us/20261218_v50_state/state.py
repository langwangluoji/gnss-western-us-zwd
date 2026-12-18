"""Seven causal forecast-analysis cycles on irregular stations, then query readout."""

import sys, time, hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
previous = here.parent / "20261217_v48_joint"
sys.path.insert(0, str(previous))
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
    Candidate,
)
from model import clocks

out = root / "v50_state"
out.mkdir(exist_ok=True)
arms = ["fixed", "filter", "transport"]


class Model(Candidate):
    def __init__(self, arm):
        super().__init__("adaptive")
        self.mode = "blind"
        self.variant = arm
        self.control = ""
        for name in ["frame", "key", "query", "edge", "value", "cell", "post", "node"]:
            delattr(self, name)
        self.start = mlp(96, 64, 34)
        self.dynamics = mlp(32 + 4 + 4, 64, 7)
        self.analysis = nn.GRUCell(32 + 4 + 8, 32)
        self.decode = nn.Sequential(nn.LayerNorm(32 + 32 + 8), mlp(72, 96, 96))
        self.register_buffer("ticks", t.arange(-6, 1))

    def encode(self, x, g, active, issue, intervention):
        # Use the layout, not eligibility computed over later frames, in every prior.
        layout = self.layout
        history = x[..., :-7]
        known = layout & history.isfinite().any(-1)
        raw, geo, _, clock = self.long.inputs
        self.long.inputs = raw, geo, known, clock
        bg = self.long(None) + self.geo(g)
        init = self.start(bg)
        h = init[..., :32].tanh()
        lag = history.isfinite().flip(-1).float().argmax(-1)
        last = history.flip(-1).gather(-1, lag[..., None]).squeeze(-1).nan_to_num()
        m = t.where(known, (last - 80) / 45, init[..., 32])
        p = (0.003 + 0.12 * init[..., 33].sigmoid() + 0.02 * lag.float()).clamp_max(1.0)
        p = t.where(known, p, t.ones_like(p))
        idx, e, ok, xy = links(g, g, layout, 12, True)
        elev = (0.5 * e[..., 2]).clamp(-1, 1).exp()
        time = clocks(issue[:, None] + self.ticks)
        losses = []
        traces = []
        for k in range(7):
            c = time[:, k, None].expand(-1, g.shape[1], -1)
            params = self.dynamics(
                t.cat([h, c, t.stack([m, p, known.float(), g[..., 2]], -1)], -1)
            )
            flow = params[..., :2]
            flow = 60 * flow / (1 + flow.square().sum(-1, keepdim=True)).sqrt()
            if self.variant != "transport" or self.control == "still":
                flow = flow * 0
            if self.control == "reverse":
                flow = -flow
            # Semi-Lagrangian departure, positive normalized neighbor weights.
            r2 = (xy + flow[:, :, None]).square().sum(-1)
            width = 15 + 85 * params[..., 2].sigmoid()
            valid = ok & gather(known, idx)
            a = normalize(
                -1.6 * t.log1p(r2 / width[..., None].square()) - e[..., 2].abs(), valid
            )
            mix = 0.5 * params[..., 3].sigmoid() * valid.any(-1)
            w = mix[..., None] * a
            neighbor = (gather(m, idx) + 80 / 45) * elev - 80 / 45
            transport = (w * (neighbor - m[..., None])).sum(-1)
            source = 0.18 * params[..., 4].tanh()
            prior = m + transport + source
            # Conditional diagonal moment propagation for the scalar ZWD state.
            process = (0.035 + 0.32 * params[..., 5].sigmoid()).square()
            noise = (0.02 + 0.16 * params[..., 6].sigmoid()).square()
            variance = (
                (1 - mix).square() * p
                + (w * elev).square().mul(gather(p, idx)).sum(-1)
                + process
            ).clamp_max(4.0)
            total = variance + noise
            gain = variance / total
            if self.variant == "fixed" or self.control == "fixed":
                gain = gain * 0 + 0.85
            y = x[..., k - 7]
            seen = y.isfinite() & layout
            delta = ((y.nan_to_num() - 80) / 45 - prior) * seen
            good = known & seen
            losses.append(
                (
                    (delta.square() + 0.012 * (total.log() + delta.square() / total))
                    * good
                ).sum()
                / good.sum().clamp_min(1)
            )
            gain = t.where(known, gain, t.ones_like(gain)) * seen
            m = prior + gain * delta
            p = (1 - gain).square() * variance + gain.square() * noise
            known = known | seen
            message = (gather(h, idx) * a[..., None]).sum(-2)
            stats = t.stack(
                [
                    m,
                    p,
                    delta,
                    (delta / total.sqrt()).clamp(-6, 6),
                    gain,
                    seen.float(),
                    transport,
                    source,
                ],
                -1,
            )
            h = self.analysis(
                t.cat([message, c, stats], -1).flatten(0, 1), h.flatten(0, 1)
            ).reshape_as(h)
            traces.append(
                t.stack(
                    [
                        prior,
                        variance,
                        m,
                        p,
                        gain,
                        transport,
                        source,
                        delta,
                        good.float(),
                    ],
                    -1,
                )
            )
        self.trace = t.stack(traces, 2)
        self.aux = t.stack(losses).mean()
        self.speed = flow.norm(dim=-1)
        a = bg + self.decode(t.cat([h, message, stats], -1))
        age = x.isfinite().flip(-1).float().argmax(-1)
        latest = (
            x.flip(-1).gather(-1, age[..., None]).squeeze(-1).nan_to_num() - 80
        ) / 45
        return a, latest, age

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        self.layout = active
        blank = x.new_full((*q.shape[:2], 336), float("nan"))
        result = super().forward(x[..., 1:], g, q, active, issue, blank)
        self.penalty = 0.5 * self.aux
        return result


def check():
    args, y = obs.batch(*(a[0] for a in tr.schedule(17, 8)))
    for arm in arms:
        t.manual_seed(17)
        net = Model(arm).cuda()
        p, _, par = net(*args)
        (
            p.square().mean()
            + 0.035 * tr.composite(p, par, y, args[2])
            + 0.35 * net.penalty
        ).backward()
        assert all(
            t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None
        )
        for v in (
            net.dynamics[-1].weight,
            net.analysis.weight_ih,
            net.long.qkv.weight,
            net.head.params[-1].weight,
        ):
            assert v.grad.abs().sum() > 0
        if arm == "transport":
            assert net.dynamics[-1].weight.grad[:2].abs().sum() > 0
        with t.no_grad():
            old = net.trace
            assert (
                (old[..., 1] > 0).all()
                and (old[..., 3] > 0).all()
                and ((old[..., 4] >= 0) & (old[..., 4] <= 1)).all()
            )
            new, _, par2 = net(*args[:-1], t.randn_like(args[-1]))
            for a, b in zip((p, *par), (new, *par2)):
                t.testing.assert_close(a, b)
            x = args[0].clone()
            x[..., -3:] = float("nan")
            net(x, *args[1:])
            t.testing.assert_close(old[:, :, :4], net.trace[:, :, :4])
            t.testing.assert_close(old[:, :, 4, :2], net.trace[:, :, 4, :2])
            assert (net.trace[:, :, -3:, 4] == 0).all()
            print("passed", arm, flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1] == "run":
        tr.Memory = Model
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
