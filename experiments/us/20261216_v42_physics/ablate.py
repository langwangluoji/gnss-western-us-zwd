"""Leave one mechanism out of the v4.0 outage-augmented model."""

import sys, hashlib, json
from pathlib import Path

here = Path(__file__).resolve().parent
v40 = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v40))
import train as tr
from outages import Robust, design, augment
from evolution import Evolution, t, links, normalize, window, gather

out = tr.root / "v42_physics"
arms = ["off", "noadv", "nodiff", "nosource", "nofeedback"]


class Ablation(Evolution):
    def __init__(self, arm):
        assert arm in arms + ["full"]
        super().__init__("lead" if arm == "off" else "physics")
        self.arm42 = arm

    def forward(self, *args, intervention=""):
        if len(args) == 7:
            args, intervention = args[:-1], args[-1]
        return super().forward(
            *args, "direct" if self.arm42 == "nofeedback" else intervention
        )

    def transport_loss(self, pred, x, g, q, active, own):
        # Causal slow background and source trend. Only the dynamic anomaly travels.
        ref = (x - 80) / 45
        avg, _, frac = window(ref[..., :-1], 72)
        valid = active & ref[..., -1].isfinite() & (frac >= 0.5)
        idx, edge, allow, xy = links(g, q, valid, 64)
        anomaly = gather(ref[..., -1].nan_to_num() - avg, idx) * t.exp(
            (edge[..., 2] / 2).clamp(-1, 1)
        )
        v = (
            65
            * self.flow_raw
            / (1 + self.flow_raw.square().sum(-1, keepdim=True)).sqrt()
        )
        if self.arm42 == "noadv":
            v = v * 0
        h = self.leads.float()
        r2 = (xy[:, :, None] + v[:, :, None, None] * h[:, None, None]).square().sum(-1)
        # Gaussian kernel variance (km²) = bandwidth² + 2 K h, K=150 km²/h.
        w = normalize(
            -r2
            / (2 * (35**2 + 2 * (0 if self.arm42 == "nodiff" else 150) * h[:, None])),
            allow[:, :, None],
        )
        adv = (w * anomaly[:, :, None]).sum(-1).diff(dim=-1)

        past = (own - 80) / 45
        recent, _, n = window(past, 36)
        earlier, _, m = window(past[..., :-36], 36)
        trend = t.where((n >= 0.5) & (m >= 0.5), (recent - earlier) / 36, 0.0)
        if self.arm42 == "nosource":
            trend = trend * 0
        residual = pred.diff(dim=-1) - trend[..., None] - adv
        good = allow.any(-1) & (xy.norm(dim=-1).masked_fill(~allow, 1e6).amin(-1) < 150)
        return (residual.square().mean(-1) * good).sum() / good.sum().clamp_min(1)


def check():
    args, y = augment(*(x[0] for x in design(17, 8)))
    t.manual_seed(17)
    ref = Robust("robustphysics").cuda()
    pred = ref(*args)[0]
    baseline = ref.penalty
    direct = ref(*args, "direct")[0]
    for a in ["full"] + arms:
        net = Ablation(a).cuda()
        net.load_state_dict(ref.state_dict())
        p = net(*args)[0]
        t.testing.assert_close(p, direct if a == "nofeedback" else pred)
        if a == "full":
            t.testing.assert_close(net.penalty, baseline, rtol=0, atol=0)
        elif a == "off":
            assert net.penalty.item() == 0
        else:
            assert net.penalty.item() != baseline.item()
        (p.square().mean() + net.penalty).backward()
        assert all(
            t.isfinite(x.grad).all() for x in net.parameters() if x.grad is not None
        )
        print(a, net.penalty.item(), flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1] == "run":
        out.mkdir(exist_ok=True)
        tr.Memory, tr.batch, tr.out = Ablation, augment, out
        sig = hashlib.sha256(
            Path(__file__).read_bytes() + (v40 / "outages.py").read_bytes()
        ).hexdigest()
        marker = out / "wrapper.txt"
        if marker.exists():
            assert marker.read_text() == sig
        marker.write_text(sig)
        plans = {}
        for a in arms:
            for s in (17, 42):
                if (out / f"{a}_{s}" / "done").exists():
                    continue
                if s not in plans:
                    plans[s] = design(s, 26000)
                tr.train(s, a, plans[s])
                t.cuda.empty_cache()
