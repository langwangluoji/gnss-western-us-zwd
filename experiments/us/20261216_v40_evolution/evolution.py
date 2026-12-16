"""Ground Field v4.0: strictly past local history, free rollout and anomaly transport."""

import torch as t
from torch import nn
from dual import Dual
from model import mlp, links, gather, normalize


def window(x, n):
    v = x[..., -n:]
    mask = v.isfinite()
    count = mask.sum(-1)
    mean = v.nan_to_num().sum(-1) / count.clamp_min(1)
    sd = (
        (
            v.nan_to_num().square().sum(-1) / count.clamp_min(1) - mean.square()
        ).clamp_min(0)
        + 1e-5
    ).sqrt()
    return mean, sd, count / n


class Evolution(Dual):
    def __init__(self, arm):
        super().__init__("dual168")
        self.mode = arm
        self.selfnet = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32))
        self.select = mlp(96 + 8 + 4, 48, 4)
        self.fuse = nn.Sequential(nn.LayerNorm(312 + 32 + 4), mlp(312 + 32 + 4, 96, 21))
        self.register_buffer("lag", t.arange(168, 0, -1))
        self.head.register_forward_pre_hook(self.capture)
        self.velocity.register_forward_hook(self.motion)

    def capture(self, module, args):
        self.context = args[0]

    def motion(self, module, args, out):
        self.flow_raw = out

    def forward(self, x, g, q, active, issue, own, intervention=""):
        field, level, _ = super().forward(x, g, q, active, issue, intervention)
        if self.mode == "blind" or intervention == "blind":
            own = t.full_like(own, float("nan"))
        z = (own - 80) / 45
        ok = z.isfinite()
        age = ok.flip(-1).float().argmax(-1)
        last = z.flip(-1).gather(-1, age[..., None]).nan_to_num()
        avail = ok.any(-1, keepdim=True)
        age = t.where(avail, age[..., None] + 1, 169)
        stats = t.stack([t.stack(window(z, n), -1) for n in (6, 24, 72, 168)], -2)
        select = t.cat(
            [
                (
                    self.context[..., 96:192]
                    if self.mode in ("lead", "physics", "reverse", "smooth")
                    else self.context[:, :, :1, 96:192].expand_as(
                        self.context[..., 96:192]
                    )
                ),
                q[:, :, None].expand(-1, -1, 7, -1),
                stats[..., 2][:, :, None].expand(-1, -1, 7, -1),
            ],
            -1,
        )
        weights = normalize(self.select(select), stats[..., 2][:, :, None] > 0)
        self.weights = weights.detach()
        split = self.mode in ("split", "lead", "physics", "reverse", "smooth")
        if split:
            bg = (weights * stats[..., 0][:, :, None]).sum(-1)
            slow = stats[..., 2, 0:1]
            features = t.cat([stats[..., 0] - slow, stats[..., 1], stats[..., 2]], -1)
        else:
            bg = t.zeros_like(field)
            features = t.cat([stats[..., 0], stats[..., 1], stats[..., 2]], -1)
        h = self.selfnet(features)
        anchor = t.exp(-age.float() / 24) * avail
        controls = t.stack(
            [
                last - bg,
                anchor.expand_as(field),
                field - bg,
                (weights * stats[..., 1][:, :, None]).sum(-1),
            ],
            -1,
        )
        extra = self.fuse(
            t.cat([self.context, h[:, :, None].expand(-1, -1, 7, -1), controls], -1)
        )
        mix = extra[..., 0].sigmoid() * anchor
        direct = field + mix * (last - field) + extra[..., 1] * 0.2
        gate = 0.95 * extra[..., 2].sigmoid()
        if self.mode in ("blind", "direct") or intervention == "direct":
            gate = gate * 0
        trajectory = [direct[..., 0]]
        for k in range(1, 7):
            carried = trajectory[-1] + field[..., k] - field[..., k - 1]
            trajectory.append(
                direct[..., k] + gate[..., k] * (carried - direct[..., k])
            )
        pred = t.stack(trajectory, -1)
        raw = self.head.raw + extra[..., 3:]
        sigma = 1 + 39 * raw[..., 0].sigmoid()
        rho = 0.97 * raw[..., 1].sigmoid()
        f = raw[..., 2:]
        f = f * (0.9 / (1 + f.square().sum(-1, keepdim=True))).sqrt()
        self.penalty = pred.new_zeros(())
        if self.mode in ("physics", "reverse", "smooth"):
            self.penalty = self.transport_loss(pred, x, g, q, active, own)
        return pred, level, (sigma, rho, f)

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
        if self.mode == "reverse":
            v = -v
        h = self.leads.float()
        r2 = (xy[:, :, None] + v[:, :, None, None] * h[:, None, None]).square().sum(-1)
        # Gaussian kernel variance (km²) = bandwidth² + 2 K h, K=150 km²/h.
        w = normalize(-r2 / (2 * (35**2 + 2 * 150 * h[:, None])), allow[:, :, None])
        adv = (w * anomaly[:, :, None]).sum(-1).diff(dim=-1)
        if self.mode == "smooth":
            adv = adv * 0
        past = (own - 80) / 45
        recent, _, n = window(past, 36)
        earlier, _, m = window(past[..., :-36], 36)
        trend = t.where((n >= 0.5) & (m >= 0.5), (recent - earlier) / 36, 0.0)
        residual = pred.diff(dim=-1) - trend[..., None] - adv
        good = allow.any(-1) & (xy.norm(dim=-1).masked_fill(~allow, 1e6).amin(-1) < 150)
        return (residual.square().mean(-1) * good).sum() / good.sum().clamp_min(1)
