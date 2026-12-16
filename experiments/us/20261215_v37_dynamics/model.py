"""Standalone field dynamics, all parameters learned from scratch."""

import math
import torch as t
from torch import nn


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


def normalize(score, valid):
    p = score.masked_fill(~valid, -1e4).softmax(-1) * valid
    return p / p.sum(-1, keepdim=True).clamp_min(1e-9)


def clocks(hour):
    return t.stack(
        [
            f((hour % period).float() * (2 * math.pi / period))
            for period in (24, 8766)
            for f in (t.sin, t.cos)
        ],
        -1,
    )


def gather(x, i):
    return x[t.arange(len(x), device=x.device)[:, None, None], i]


def links(g, q, active, k, exclude=False):
    off = g[:, None, :, :3] - q[:, :, None, :3]
    d = off[..., :2].square().sum(-1)
    masked = d.masked_fill(~active[:, None], 1e5)
    if exclude:
        masked = masked.masked_fill(
            t.eye(g.shape[1], device=g.device, dtype=t.bool), 1e5
        )
    nearest, idx = masked.topk(k, largest=False)
    rel = off.gather(2, idx[..., None].expand(-1, -1, -1, 3))
    km = rel[..., :2] * 1000
    r = km.norm(dim=-1)
    edge = t.cat(
        [km / (10 + r[..., None]), rel[..., 2:] * 3, t.log1p(r[..., None] / 25)], -1
    )
    return idx, edge, nearest < 1e4, km


class Field(nn.Module):
    def __init__(self, arm, w=64):
        super().__init__()
        self.arm = arm
        self.flow = arm in ("flow", "physical", "smooth")
        self.w = w
        self.geo = mlp(8, w, w)
        self.long = mlp(24, w, w)
        self.frame = mlp(10, w, w)
        self.key = nn.Linear(w, 16)
        self.query = nn.Linear(w, 16)
        self.edge = mlp(4, 24, 2)
        self.value = nn.Linear(w, 32)
        self.cell = (nn.GRU if arm == "gru" else nn.LSTM)(w + 32, w, batch_first=True)
        self.post = mlp(w + 32, w, w)
        self.node = nn.Sequential(nn.LayerNorm(w), mlp(w, 2 * w, w))
        self.spatial = mlp(4, 32, 4)
        self.qk = nn.Linear(w, 32)
        self.sk = nn.Linear(w, 32)
        self.sv = nn.Linear(w, w)
        self.local = mlp(2 * w + 4, w, w)
        self.velocity = mlp(w, 32, 2)
        self.lead = nn.Embedding(7, w)
        self.time = nn.Linear(4, w, bias=False)
        self.out = nn.Sequential(nn.LayerNorm(w * 3 + 10), mlp(w * 3 + 10, 128, 1))
        self.register_buffer("leads", t.arange(7))
        self.register_buffer("widths", t.tensor([18.0, 45.0, 95.0, 200.0]))
        self.register_buffer("xy", t.arange(6))
        self.register_buffer(
            "bin_end", t.tensor([0, 1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 96, 161])
        )
        self.register_buffer("rot", t.tensor([[0.0, -1.0], [1.0, 0.0]]))

    def encode(self, x, g, active, issue, intervention):
        # 168 hourly observations in chronological order. Station inputs only.
        b, s, _ = x.shape
        ok = t.isfinite(x) & active[:, :, None]
        zz = ((x.nan_to_num() - 80) / 45) * ok
        # Causal summary through t-7 for initializing the seven recent frames.
        ends = self.bin_end
        z = zz[:, :, :-7].flip(2)
        mask = ok[:, :, :-7].flip(2)

        def pool(v):
            a = t.nn.functional.pad(v.float().cumsum(2), (1, 0))
            return a.index_select(2, ends).diff(dim=2)

        n = pool(mask)
        long = self.long(t.cat([pool(z) / n.clamp_min(1), n / ends.diff()], -1))
        geo = self.geo(g)
        d = zz.diff(dim=2)[:, :, -7:]
        pair = ok[:, :, -7:] & ok[:, :, -8:-1]
        recent = ok[:, :, -7:]
        values = zz[:, :, -7:]
        clock = clocks(issue[:, None] + self.leads - 6)
        raw = t.cat(
            [
                t.stack(
                    [
                        values,
                        4 * d * pair,
                        recent.float(),
                        pair.float(),
                        g[:, :, 2, None].expand_as(d),
                        g[:, :, -1, None].expand_as(d),
                    ],
                    -1,
                ),
                clock[:, None].expand(-1, s, -1, -1),
            ],
            -1,
        )
        f = self.frame(raw) + geo[:, :, None] + long[:, :, None]
        idx, edge, valid, _ = links(g, g, active, 16, True)

        # Two directed heads: relative geometry plus current station state.
        def message(v, avail):
            nt = v.shape[2]
            k = gather(self.key(v), idx).view(b, s, 16, nt, 2, 8)
            q = self.query(v).view(b, s, 1, nt, 2, 8)
            logit = (
                (k * q).sum(-1) / math.sqrt(8)
                + self.edge(edge)[:, :, :, None]
                - edge[..., 3, None, None]
            )
            allow = valid[..., None] & gather(avail, idx)
            weight = normalize(
                logit.permute(0, 1, 3, 4, 2), allow.transpose(2, 3)[:, :, :, None]
            )
            data = gather(self.value(v), idx).reshape(b, s, 16, nt, 2, 16)
            return (
                (weight[..., None] * data.permute(0, 1, 3, 4, 2, 5)).sum(-2).flatten(-2)
            )

        if self.arm == "late":
            m = t.zeros((b, s, 7, 32), device=x.device)
        else:
            m = message(f, recent)
            if intervention == "shuffle":
                m = t.cat([m[:, :, :6].flip(2), m[:, :, 6:]], 2)
        h = self.cell(t.cat([f, m], -1).flatten(0, 1))[0][:, -1].reshape(b, s, -1)
        if self.arm == "late":
            last = message(h[:, :, None], recent.any(2, keepdim=True)).squeeze(2)
        else:
            last = m[:, :, -1]
        a = h + self.post(t.cat([h, last], -1)) + geo + long
        a = a + self.node(a)
        age = ok.flip(2).float().argmax(2)
        latest = zz.flip(2).gather(2, age[..., None]).squeeze(-1)
        return a, latest, age

    def forward(self, x, g, q, active, issue, intervention=""):
        b, n, _ = q.shape
        active = active & t.isfinite(x).any(2)
        a, z, age = self.encode(x, g, active, issue, intervention)
        idx, edge, valid, xy = links(g, q, active, 64)
        q0 = self.geo(q) + self.time(clocks(issue))[:, None]
        sim = (
            self.qk(q0).view(b, n, 1, 4, 8)
            * gather(self.sk(a), idx).view(b, n, 64, 4, 8)
        ).sum(-1) / math.sqrt(8)
        score = (
            sim + self.spatial(edge) - gather(age, idx)[..., None].float().log1p() * 0.6
        ).transpose(2, 3)
        val = gather(self.sv(a), idx).view(b, n, 64, 4, -1).transpose(2, 3)
        zloc = gather(z, idx)
        # Map observed ZWD to query height for a differentiable transport reference.
        lifted = ((zloc * 45 + 80) * t.exp((edge[..., 2] / 2).clamp(-1, 1)) - 80) / 45

        def read(shift):
            r2 = (xy[:, :, None] - shift[:, :, :, None]).square().sum(-1)
            s = (
                score[:, :, None]
                - t.log1p(r2[:, :, :, None, :] / self.widths[:, None].square()) * 1.7
            )
            weights = normalize(s, valid[:, :, None, None])
            hidden = (weights.unsqueeze(-2) @ val[:, :, None]).squeeze(-2).flatten(-2)
            level = (weights * lifted[:, :, None, None]).sum(-1)
            return hidden, level

        base, init = read(t.zeros_like(xy[:, :, :1]))
        state = self.local(t.cat([q0, base.squeeze(2), init.squeeze(2)], -1))
        raw = self.velocity(state)
        velocity = raw / (1 + raw.square().sum(-1, keepdim=True)).sqrt() * 65
        direction = velocity
        if intervention == "flip":
            direction = -velocity
        if intervention == "rotate":
            direction = velocity @ self.rot
        if intervention == "still" or not self.flow:
            direction = direction * 0
        # Semi-Lagrangian departure point x-v*h.
        hidden, levels = read(-direction[:, :, None] * self.leads[None, None, :, None])
        token = self.lead(self.leads) + self.time(clocks(issue[:, None] + self.leads))
        feat = t.cat(
            [
                hidden,
                state[:, :, None].expand(-1, -1, 7, -1),
                token[:, None].expand(-1, n, -1, -1),
                levels,
                init.expand(-1, -1, 7, -1),
                velocity[:, :, None].expand(-1, -1, 7, -1) / 65,
            ],
            -1,
        )
        pred = self.out(feat).squeeze(-1) + levels.mean(-1)
        return pred, levels.mean(-1), velocity


def objective(pred, transport, target, q, arm):
    mask = t.isfinite(target)
    err = (pred - target.nan_to_num()) * mask
    loss = err.square().sum() / mask.sum().clamp_min(1)
    km = (q[:, :, None, :2] - q[:, None, :, :2]).norm(dim=-1) * 1000
    valid = mask[:, :, None, :] & mask[:, None, :, :]
    w = ((km > 0) & (km <= 150)) / (1 + (km / 50) ** 2)
    w = w[..., None] * valid
    loss = loss + 0.25 * (
        (err[:, :, None] - err[:, None]).square() * w
    ).sum() / w.sum().clamp_min(1)
    if arm in ("physical", "smooth"):
        expected = transport.diff(dim=2) if arm == "physical" else 0
        loss = loss + 0.5 * (pred.diff(dim=2) - expected).square().mean()
    return loss
