"""Station-shared temporal encoders. All tokens use pre-issue observations."""

import torch as t
from torch import nn
from torch.nn import functional as F
from model import normalize, mlp
from evolution import Evolution

arms = ["shared", "tcn", "fixed", "adaptive", "mixer", "ssm"]
limits = dict(shared=168, tcn=96, fixed=168, adaptive=336, mixer=336, ssm=240)


class Bank(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.arm = kind
        self.n = limits[kind]
        self.register_buffer("caps", t.tensor([24, 72, 168, 336]))
        self.register_buffer("ages", t.arange(self.n - 1, -1, -1))
        self.out = mlp(32, 64, 96)
        self.pool = nn.Linear(32, 1)
        if kind == "shared":
            self.conv = nn.Conv1d(2, 32, 6, 6)
            self.lstm = nn.LSTM(32, 32, batch_first=True)
        elif kind == "tcn":
            self.embed = nn.Linear(2, 16)
            self.convs = nn.ModuleList(
                [nn.Conv1d(16, 16, 3, dilation=d) for d in [1, 2, 4, 8, 16, 32]]
            )
            self.read = nn.Linear(16, 32)
        elif kind in ("fixed", "adaptive"):
            # Multi-resolution recent-to-remote patches, non-overlapping.
            self.bands = [(0, 24, 2), (24, 72, 6), (72, 168, 12), (168, 336, 24)]
            self.emb = nn.ModuleList([nn.Linear(2 * w, 32) for _, _, w in self.bands])
            ages = t.cat([t.arange(a, b, w) for a, b, w in self.bands])
            self.register_buffer("ends", ages)
            self.position = nn.Parameter(t.randn(len(ages), 32) * 0.02)
            self.qkv = nn.Linear(32, 96)
            self.norm = nn.LayerNorm(32)
            self.ff = nn.Sequential(nn.LayerNorm(32), mlp(32, 48, 32))
            self.gating = mlp(32 + 8 + 4, 32, 4)
        elif kind == "mixer":
            self.parts = nn.ModuleList([mlp(3, 24, 32) for _ in range(3)])
            self.combine = mlp(96, 64, 32)
        elif kind == "ssm":
            self.conv = nn.Conv1d(2, 64, 6, 6)
            self.read = nn.Linear(32, 32)

    def forward(self, unused):
        x, g, active, _ = self.inputs
        own, q = self.own
        b, s = x.shape[:2]
        both = t.cat(
            [
                x[..., -self.n :].masked_fill(~active[..., None], float("nan")),
                own[..., -self.n :],
            ],
            1,
        )
        ok = both.isfinite()
        ok[:, :s, -7:] = False
        ok = ok.flatten(0, 1)
        z = ((both.flatten(0, 1).nan_to_num() - 80) / 45) * ok
        raw = t.stack([z, ok.float()], -1)
        self.weights = z.new_zeros(b, s, 4)
        if self.arm == "shared":
            h = self.lstm(F.silu(self.conv(raw.transpose(1, 2))).transpose(1, 2))[0]
            valid = ok.reshape(len(z), -1, 6).any(-1)
        elif self.arm == "tcn":
            y = self.embed(raw).transpose(1, 2)
            for conv in self.convs:
                y = y + F.silu(conv(F.pad(y, (2 * conv.dilation[0], 0))))
            h = self.read(y.transpose(1, 2))
            valid = ok
        elif self.arm in ("adaptive", "fixed"):
            r = raw.flip(1)
            if self.arm == "fixed":
                r = F.pad(r, (0, 0, 0, 168))
            a = []
            m = []
            for (left, right, w), project in zip(self.bands, self.emb):
                patch = r[:, left:right].reshape(len(z), -1, w, 2)
                a.append(project(patch.flatten(2)))
                m.append(patch[..., 1].bool().any(-1))
            h = t.cat(a, 1) + self.position
            valid = t.cat(m, 1)
            query, key, value = (
                self.qkv(self.norm(h))
                .reshape(len(z), -1, 3, 2, 16)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            # Newer queries cannot see older tokens outside their candidate horizon.
            mask = valid[:, None, None, :] & (self.ends[:, None] >= self.ends[None, :])
            att = normalize((query @ key.transpose(-1, -2)) * 0.25, mask)
            h = h + (att @ value).transpose(1, 2).flatten(2)
            h = h + self.ff(h)
        elif self.arm == "mixer":
            parts = []
            for w, layer in zip([2, 6, 24], self.parts):
                count = ok.reshape(len(z), -1, w).sum(-1)
                total = z.reshape(len(z), -1, w).sum(-1)
                avg = total / count.clamp_min(1)

                def smooth(y):
                    return F.avg_pool1d(y[:, None], 5, 1, 2).squeeze(1)

                trend = smooth(total) / smooth(count.float()).clamp_min(0.01)
                item = layer(
                    t.stack([trend, (avg - trend) * (count > 0), count / w], -1)
                )
                parts.append(item.repeat_interleave(w // 2, 1))
            h = self.combine(t.cat(parts, -1))
            valid = ok.reshape(len(z), -1, 2).any(-1)
        else:
            # Input-selective diagonal state recurrence evaluated by prefix sums.
            v, rate = self.conv(raw.transpose(1, 2)).transpose(1, 2).chunk(2, -1)
            valid = ok.reshape(len(z), -1, 6).any(-1)
            step = (0.02 + 0.38 * rate.sigmoid()) * valid[..., None]
            decay = (-step.cumsum(1)).exp()
            state = decay * ((-(-step).expm1()) * v.tanh() / decay).cumsum(1)
            h = self.read(state) * v.sigmoid()
        score = self.pool(h).squeeze(-1)
        if self.arm in ("adaptive", "fixed"):
            avail = valid[:, None, :] & (self.ends[None, None, :] < self.caps[:, None])
            mix = normalize(score[:, None, :], avail)
            desc = mix @ h
            geometry = t.cat([g, q], 1).flatten(0, 1)
            frac = t.stack([ok[:, -k:].float().mean(1) for k in [24, 72, 168, 336]], 1)
            logits = self.gating(t.cat([desc[:, 0], geometry, frac], 1))
            weight = normalize(logits, avail.any(-1))
            if self.arm == "fixed":
                weight = t.zeros_like(weight)
                weight[:, 2] = 1
            self.weights = weight.reshape(b, -1, 4)[:, :s].detach()
            self.own_weights = weight.reshape(b, -1, 4)[:, s:].detach()
            prob = (weight[:, None] @ mix).squeeze(1)
        else:
            prob = normalize(score, valid)
        self.mass = prob.detach()
        pooled = (prob[:, None] @ h).squeeze(1)
        enc = (self.out(pooled) * ok.any(1, keepdim=True)).reshape(b, -1, 96)
        self.target = enc[:, s:]
        return enc[:, :s]


class Candidate(Evolution):
    def __init__(self, name):
        super().__init__("physics")
        self.long = Bank(name.removeprefix("lag"))
        self.local_projection = nn.Linear(96, 32, bias=False)
        self.selfnet.register_forward_hook(self.combine)
        if name.startswith("lag"):
            self.arm = "mix"
            self.mix = mlp(196, 64, 64)
            nn.init.zeros_(self.mix[-1].weight)
            nn.init.zeros_(self.mix[-1].bias)
            self.register_buffer("prior", t.eye(8) * 3)

    def combine(self, module, args, res):
        return res + self.local_projection(self.long.target)

    def forward(self, x, g, q, active, issue, own, intervention=""):
        if intervention == "blind":
            own = t.full_like(own, float("nan"))
        self.long.own = own, q
        if self.long.n < 168:
            x = x.masked_fill(
                t.arange(336, device=x.device) < 336 - self.long.n, float("nan")
            )
            own = own.masked_fill(
                t.arange(336, device=x.device) < 336 - self.long.n, float("nan")
            )
        return super().forward(x, g, q, active, issue, own[..., -168:], intervention)
