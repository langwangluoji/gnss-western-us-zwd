"""Inductive attention benchmark with a fixed height-adjusted base measure.

This deterministic context encoder borrows patching, set self-attention, and
cross-attention. It is not a reproduction of a latent neural process.
"""

import math
import torch as t
from torch import nn


def ff(n, w, m):
    return nn.Sequential(nn.Linear(n, w), nn.GELU(), nn.Linear(w, m))


def clock(x):
    return t.stack(
        [
            f((x % period).float() * (2 * math.pi / period))
            for period in (24, 8766)
            for f in (t.sin, t.cos)
        ],
        -1,
    )


def norm(logits, valid):
    p = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
    return p / p.sum(-1, keepdim=True).clamp_min(1e-12)


def take(x, idx):
    return x[t.arange(len(x), device=x.device)[:, None, None], idx]


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.day = nn.Linear(48, 64)
        self.hour = nn.Linear(2, 64)
        self.cls = ff(12, 64, 64)
        self.pos = nn.Parameter(0.02 * t.randn(1, 22, 64))
        self.att = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 192)) for _ in range(2)]
        )
        self.mix = nn.ModuleList([nn.Linear(64, 64) for _ in range(2)])
        self.ffn = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(64), ff(64, 192, 64)) for _ in range(2)]
        )
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 96))

    def forward(self, x, g, time):
        b, n, length = x.shape
        assert length == 336
        mask = x.isfinite()
        raw = t.stack([((x - 80) / 45).nan_to_num(), mask.float()], -1)
        day = self.day(raw.reshape(b * n, 14, 48))
        hour = self.hour(raw[:, :, -7:].reshape(b * n, 7, 2))
        cls = self.cls(t.cat([g, clock(time)[:, None].expand(-1, n, -1)], -1))
        h = t.cat([cls.reshape(b * n, 1, 64), day, hour], 1) + self.pos
        valid = t.cat(
            [
                t.ones_like(mask[..., :1]),
                mask.reshape(b, n, 14, 24).any(-1),
                mask[..., -7:],
            ],
            -1,
        )
        for att, proj, mlp in zip(self.att, self.mix, self.ffn):
            q, k, v = att(h).reshape(-1, 22, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
            prob = norm(
                0.25 * (q @ k.transpose(-1, -2)), valid.reshape(b * n, 1, 1, 22)
            )
            h = h + proj((prob @ v).transpose(1, 2).reshape(-1, 22, 64))
            h = h + mlp(h)
        return self.out(h[:, 0]).reshape(b, n, 96)


def neighbourhood(g, q, available, age, k):
    offset = g[:, None, :, :3] - q[:, :, None, :3]
    sq = offset[..., :2].square().sum(-1) * 1e6
    distance, idx = sq.masked_fill(~available[:, None], 1e10).topk(k, largest=False)
    valid = distance < 1e9
    diff = offset.gather(2, idx[..., None].expand(-1, -1, -1, 3))
    d = distance.sqrt()
    height = diff[..., 2] * 3
    stale = take(age, idx).float().log1p()
    attrs = t.cat(
        [
            diff[..., :2] * 1000 / (d[..., None] + 10),
            height[..., None],
            t.log1p(d / 25)[..., None],
            stale[..., None],
        ],
        -1,
    )
    return idx, valid, attrs, distance


class RelativeRead(nn.Module):
    """Source self-attention or one lead-indexed cross-attention layer."""

    def __init__(self):
        super().__init__()
        self.src = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192))
        self.dest = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96))
        self.bias = ff(5, 48, 6)
        self.combine = nn.Linear(96 + 6, 96)
        self.post = nn.Sequential(nn.LayerNorm(96), ff(96, 228, 96))

    def forward(self, h, q, edges, level):
        idx, valid, attrs, _ = edges
        b, n, length, _ = q.shape
        k, v = self.src(h).reshape(b, -1, 2, 6, 16).unbind(2)
        keys = take(k, idx).transpose(2, 3)
        values = take(v, idx).transpose(2, 3)
        qk = self.dest(q).reshape(b, n, length, 6, 16).transpose(2, 3)
        logits = (qk @ keys.transpose(-1, -2)) * 0.25 + self.bias(attrs).transpose(
            2, 3
        )[:, :, :, None, :]
        prob = norm(logits, valid[:, :, None, None])
        message = (prob @ values).transpose(2, 3).reshape(b, n, length, 96)
        lifted = (prob @ level[:, :, None, :, None]).squeeze(-1).transpose(2, 3)
        x = q + self.combine(t.cat([message, lifted], -1))
        return x + self.post(x)


class AttentionField(nn.Module):
    def __init__(self, variant="attention"):
        super().__init__()
        assert variant == "attention"
        self.time = Temporal()
        self.source = nn.ModuleList([RelativeRead(), RelativeRead()])
        self.prior = nn.Sequential(nn.LayerNorm(96), ff(96, 64, 2))
        self.lead = nn.Embedding(7, 96)
        self.query = ff(14, 96, 96)
        self.layers = nn.ModuleList([RelativeRead(), RelativeRead()])
        self.out = nn.Sequential(nn.LayerNorm(96), ff(96, 192, 19))
        self.register_buffer("leads", t.arange(7))

    def encode(self, x, g, active, issue):
        ok = t.isfinite(x) & active[..., None]
        age = ok.flip(-1).float().argmax(-1)
        latest = x.flip(-1).gather(2, age[..., None]).squeeze(-1).nan_to_num()
        valid = ok[..., -168:].any(-1)
        edges = neighbourhood(g, g, valid, age, 16)
        lifted = (
            take(latest, edges[0]) * t.exp((edges[2][..., 2] / 2.2).clamp(-1, 1)) - 80
        ) / 45
        h = self.time(x.masked_fill(~ok, float("nan")), g, issue)
        for layer in self.source:
            h = layer(h, h[:, :, None], edges, lifted).squeeze(2)
        return (
            h,
            latest,
            age,
            valid,
        )

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        assert x.size(-1) == 337 and not intervention
        prev, y0, _, had = self.encode(x[..., :-1], g, active, issue - 1)
        p, sd = self.prior(prev).unbind(-1)
        sd = 2 + 38 * sd.sigmoid()
        valid = had & x[..., -1].isfinite()
        innovation = ((x[..., -1].nan_to_num() - y0) / 45 - 0.25 * p) * valid
        self.penalty = (
            0.5
            * (
                (
                    innovation.square()
                    + 0.015 * (sd.log() + 0.5 * (innovation * 45 / sd).square())
                )
                * valid
            ).sum()
            / valid.sum().clamp_min(1)
        )
        h, latest, age, valid = self.encode(x[..., 1:], g, active, issue)
        edges = neighbourhood(g, q, valid, age, 64)
        idx, allowed, attrs, d2 = edges
        adjusted = (
            take(latest, idx) * t.exp((attrs[..., 2] / 2.2).clamp(-1, 1)) - 80
        ) / 45
        weights = norm(-(d2 + 25).log() - 0.8 * attrs[..., 4], allowed)
        baseline = (weights * adjusted).sum(-1, keepdim=True)
        support = (weights * attrs[..., 3]).sum(-1, keepdim=True)
        stat = t.cat([q, baseline, support], -1)[:, :, None].expand(-1, -1, 7, -1)
        time = clock(issue[:, None] + self.leads)[:, None].expand(-1, q.size(1), -1, -1)
        state = self.query(t.cat([stat, time], -1)) + self.lead(self.leads)
        for block in self.layers:
            state = block(h, state, edges, adjusted)
        raw = self.out(state)
        mu = baseline + raw[..., 0]
        scale = 1 + 39 * raw[..., 1].sigmoid()
        memory = 0.97 * raw[..., 2].sigmoid()
        f = raw[..., 3:]
        f = f * (0.9 / (1 + f.square().sum(-1, keepdim=True))).sqrt()
        return mu, baseline.expand_as(mu), (scale, memory, f)
