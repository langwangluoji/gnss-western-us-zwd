"""Gaussian trajectory with station-local AR innovations and shared factors."""

import math, torch as t
from torch import nn
from history import History


class Decode(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.mean = mean
        self.params = nn.Sequential(
            nn.LayerNorm(312), nn.Linear(312, 96), nn.SiLU(), nn.Linear(96, 18)
        )

    def forward(self, f):
        self.raw = self.params(f)
        return self.mean(f)


class Process(History):
    def __init__(self, variant, kind):
        super().__init__(variant)
        self.head = Decode(self.head)
        self.kind = kind

    def forward(self, *args):
        mean, level, v = super().forward(*args)
        raw = self.head.raw
        # Millimetres. Shared squared norm below 0.9 leaves a positive local variance.
        sigma = 2 + 38 * raw[..., 0].sigmoid()
        rho = 0.97 * raw[..., 1].sigmoid()
        f = raw[..., 2:]
        f = f * (0.9 / (1 + f.square().sum(-1, keepdim=True))).sqrt()
        if self.kind == "diag":
            rho = rho * 0
        if self.kind != "joint":
            f = f * 0
        return mean, level, (sigma, rho, f)


def local(f):
    return (1 - f.square().sum(-1)).clamp_min(0.09).sqrt()


def temporal(rho, f, lag):
    # lag one or six
    memory = rho[..., 1:] if lag == 1 else math.prod(rho[..., 1:].split(1, dim=-1))
    u, v = f[..., :-lag, :], f[..., lag:, :]
    return (u * v).sum(-1) + local(u) * local(v) * memory


def masked_avg(x, m):
    return (x * m).sum() / m.sum().clamp_min(1)


def copula(a, b, r):
    r = r.clamp(-0.995, 0.995)
    return 0.5 * (
        (1 - r.square()).log()
        + (r.square() * (a.square() + b.square()) - 2 * r * a * b) / (1 - r.square())
    )


def risk(pred, params, target, q):
    s, r, f = params
    mask = target.isfinite()
    z = (pred - target.nan_to_num()) * 45 / s
    loss = masked_avg(s.log() + 0.5 * z.square(), mask)
    for lag in (1, 6):
        m = mask[..., :-lag] & mask[..., lag:]
        loss = loss + 0.2 * masked_avg(
            copula(z[..., :-lag], z[..., lag:], temporal(r, f, lag)), m
        )
    km = (q[:, :, None, :2] - q[:, None, :, :2]).norm(dim=-1) * 1000
    m = mask[:, None] & mask[:, :, None]
    w = m * ((km > 0) & (km <= 150))[..., None]
    rspace = t.einsum("bith,bjth->bijt", f, f)
    return loss + 0.25 * masked_avg(copula(z[:, :, None], z[:, None], rspace), w)

