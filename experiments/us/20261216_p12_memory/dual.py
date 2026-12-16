"""Keep the last seven issue-relative hourly graph updates; replace long pooling."""

import torch as t
from torch import nn
from model import mlp, normalize, links, clocks
from transport import Transport


class Background(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.conv = nn.Sequential(nn.Conv1d(2, 32, 6, stride=6), nn.SiLU())
        self.rnn = nn.LSTM(32, 48, batch_first=True)
        self.pool = nn.Linear(48, 1)
        self.gate = mlp(18, 48, 4)
        self.out = mlp(48, 96, 96)
        self.register_buffer("caps", t.tensor([24, 72, 168, 336]))
        self.register_buffer("age", t.arange(335, -1, -1))

    def forward(self, unused):
        x, g, m, issue = self.inputs
        b, s, _ = x.shape
        # Separate recent seven hours from background. No future frames enter the gate.
        ok = x.isfinite() & m[..., None] & (self.age >= 7)
        z = t.where(ok, (x - 80) / 45, 0.0)
        tokens = (
            self.conv(t.stack([z, ok.float()], 2).flatten(0, 1)).transpose(1, 2).flip(1)
        )
        h = self.rnn(tokens)[0].reshape(b, s, 56, 48)
        mask = ok.reshape(b, s, 56, 6).any(-1).flip(-1)
        allowed = mask[:, :, None] & (self.age.flip(0)[::6] < self.caps[:, None])
        att = normalize(self.pool(h).transpose(-1, -2), allowed)
        _, edge, valid, _ = links(g, g, m, 16, True)
        density = (edge[..., 3] * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        k = ok[:, :, -24:-7]
        v = z[:, :, -24:-7]
        n = k.sum(-1).clamp_min(1)
        mean = v.sum(-1) / n
        std = ((v.square().sum(-1) / n - mean.square()).clamp_min(0) + 1e-6).sqrt()
        stat = t.stack(
            [density, mean, std, k.float().mean(-1), v[:, :, -1], k[:, :, -1].float()],
            -1,
        )
        feat = t.cat([g, stat, clocks(issue - 7)[:, None].expand(-1, s, -1)], -1)
        weight = self.gate(feat).softmax(-1)
        if self.arm == "dual168":
            weight = (self.caps == 168).float().expand_as(weight)
        self.weights = weight.detach()
        self.mass = (att.detach() * weight.detach()[..., None]).sum(2)
        return self.out(((att @ h) * weight[..., None]).sum(2))


class Dual(Transport):
    def __init__(self, arm):
        super().__init__("base")
        self.long = Background(arm)

    def forward(self, x, g, q, active, issue, intervention=""):
        if self.long.arm == "dual168":
            x = x.masked_fill(self.long.age >= 168, float("nan"))
        self.long.inputs = x, g, active & x[:, :, -168:].isfinite().any(-1), issue
        out = super().forward(x[:, :, -168:], g, q, active, issue, intervention)
        self.history_weights = t.nn.functional.pad(self.long.weights, (1, 0))
        self.patch_weights = self.long.mass
        self.delay_weights = t.ones_like(self.history_weights[:, :, :1])
        self.caps = t.nn.functional.pad(self.long.caps, (1, 0), value=6)
        self.delays = self.caps[:1] * 0
        return out
