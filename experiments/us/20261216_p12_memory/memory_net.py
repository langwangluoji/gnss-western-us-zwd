"""Reference-only temporal features and directed station-lag attention."""

import torch as t
from torch import nn
from model import links, normalize, gather, mlp, clocks
from transport import Transport


class Memory(Transport):
    def __init__(self, arm):
        super().__init__("base")
        self.arm12 = arm
        self.cap = int(arm[1:]) if arm[1:].isdigit() else 336
        for key in ["long", "frame", "key", "query", "edge", "value", "cell", "post"]:
            delattr(self, key)
        # Six-hour disjoint patches; the reverse RNN starts at issue time.
        self.conv = nn.Sequential(nn.Conv1d(2, 32, 6, stride=6), nn.SiLU())
        self.rnn = nn.LSTM(32, 48, batch_first=True)
        self.recent = mlp(8, 32, 32)
        self.gate = mlp(32 + 8 + 4 + 2, 48, 5)
        self.global_logits = nn.Parameter(t.zeros(5))
        self.pool = nn.Linear(48, 1)
        self.mixnode = mlp(48 + 32 + 96 + 4, 128, 96)
        self.neighbor = nn.Linear(32, 24)
        self.ask = nn.Linear(96, 24)
        self.relation = mlp(5, 32, 1)
        self.wind = mlp(96, 32, 2)
        self.send = nn.Linear(32, 32)
        self.post = mlp(128, 96, 96)
        self.register_buffer("back", t.arange(335, -1, -1))
        self.register_buffer("caps", t.tensor([6, 24, 72, 168, 336]))
        self.register_buffer("delays", t.tensor([0, 1, 2, 3, 6, 9, 12]))
        self.register_buffer("patch", t.arange(56))

    def forward(self, x, g, q, active, issue, intervention=""):
        assert x.shape[-1] == 336
        self.hist = x.masked_fill(self.back >= self.cap, float("nan"))
        # Current anchors and availability are common to all >168 h arms.
        return super().forward(
            self.hist[:, :, -168:], g, q, active, issue, intervention
        )

    def encode(self, x, g, active, issue, intervention):
        b, s, _ = x.shape
        ok = self.hist.isfinite() & active[..., None]
        z = t.where(ok, (self.hist - 80) / 45, 0.0)
        src = t.stack([z, ok.float()], 2)
        tokens = self.conv(src.flatten(0, 1)).transpose(1, 2).flip(1)
        h = self.rnn(tokens)[0].reshape(b, s, 56, 48)
        valid = ok.reshape(b, s, 56, 6).any(-1).flip(-1)
        # Soft attention within each prefix, with no dependence on older frames.
        allowed = (self.patch * 6 < self.caps[:, None]) & valid[:, :, None]
        alpha = normalize(self.pool(h).transpose(-1, -2), allowed)
        summaries = alpha @ h
        idx, edge, near, xy = links(g, g, active, 16, True)
        windows = src.unfold(-1, 4, 1).index_select(3, 332 - self.delays)
        recent = self.recent(windows.transpose(2, 3).flatten(-2))
        clock = clocks(issue)[:, None].expand(-1, s, -1)
        density = (edge[..., 3] * near).sum(-1) / near.sum(-1).clamp_min(1)
        condition = t.cat(
            [
                recent[:, :, 0],
                g,
                clock,
                density[..., None],
                ok[:, :, -6:].float().mean(-1, keepdim=True),
            ],
            -1,
        )
        logits = self.gate(condition)
        if self.arm12[1:].isdigit():
            weight = (self.caps == self.cap).float().expand(b, s, -1)
        elif self.arm12 == "global":
            weight = self.global_logits.softmax(-1).expand(b, s, -1)
        else:
            weight = logits.softmax(-1)
        self.history_weights = weight.detach()
        self.patch_weights = (alpha.detach() * weight.detach()[..., None]).sum(2)
        summary = (summaries * weight[..., None]).sum(-2)
        a = self.mixnode(t.cat([summary, recent[:, :, 0], self.geo(g), clock], -1))
        # Directed edge from station j at time t-lag to station i at t.
        lags = self.delays if self.arm12 in ("lag", "flowlag") else self.delays[:1]
        r = recent[:, :, : len(lags)]
        key = gather(self.neighbor(r), idx)
        score = (self.ask(a)[:, :, None, None] * key).sum(-1) / 24**0.5
        rel = t.cat(
            [
                edge[:, :, :, None].expand(-1, -1, -1, len(lags), -1),
                (lags / 12).view(1, 1, 1, -1, 1).expand(b, s, 16, -1, 1),
            ],
            -1,
        )
        score = score + self.relation(rel).squeeze(-1) - rel[..., 3]
        if self.arm12 == "flowlag":
            raw = self.wind(a)
            v = 65 * raw / (1 + raw.square().sum(-1, keepdim=True)).sqrt()
            if intervention == "reverse_lag":
                v = -v
            departure = xy[:, :, :, None] + v[:, :, None, None] * lags[:, None]
            # Penalize departure error relative to the zero-speed distance.
            score = (
                score
                - t.log1p(departure.square().sum(-1) / 60**2)
                + t.log1p(xy.square().sum(-1) / 60**2)[..., None]
            )
        allow = near[..., None] & gather(ok.index_select(2, 335 - lags), idx)
        att = normalize(score.flatten(2), allow.flatten(2)).view_as(score)
        self.delay_weights = att.detach().sum(2)
        msg = (att[..., None] * gather(self.send(r), idx)).sum((2, 3))
        a = a + self.post(t.cat([a, msg], -1))
        a = a + self.node(a)
        age = ok[:, :, -168:].flip(-1).float().argmax(-1)
        latest = z.flip(-1).gather(-1, age[..., None]).squeeze(-1)
        return a, latest, age

