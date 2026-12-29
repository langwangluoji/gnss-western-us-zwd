"""A directional space-time read for either archived backbone. No data access."""

import sys

import torch as t
from torch import nn
from torch.nn import functional as F

from world import PRIOR

sys.path.insert(0, str(PRIOR))
from real_models import make as native, core_sha256  # noqa: E402, F401

ARMS = ("native", "unsigned", "signed")
BACKBONES = ("attention", "111")


def expand(obs, xy, q, issue):
    b = obs.size(0)
    x = obs.new_full((b, 64, 337), float("nan"))
    x[:, :16, -13:] = obs
    g = obs.new_zeros((b, 64, 8))
    g[:, :16, :2] = xy / 1000
    query = obs.new_zeros((b, q.size(1), 8))
    query[..., :2] = q / 1000
    return x, g, query, x.isfinite().any(-1), issue


def evidence(raw, xy):
    """[...,16,13] mm and [...,16,2] km -> [...,2,3] oriented evidence.

    The paired availability product appears in BOTH outer products. The i,j
    ordering is immaterial because the spatial and temporal parts are odd.
    """
    valid = raw.isfinite()
    y = raw.nan_to_num()
    avg = y.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    z = t.where(valid, (y - avg) / 20, 0.0)
    off = (xy.unsqueeze(-3) - xy.unsqueeze(-2)) / 90
    w = off * t.exp(-0.5 * (off * off).sum(-1, keepdim=True))
    terms = []
    for d in (1, 3, 6):
        both = (valid[..., :-d] & valid[..., d:]).float()
        f = (z[..., :-d] * both) @ (z[..., d:] * both).transpose(-2, -1)
        n = both @ both.transpose(-2, -1)
        # Full pair sum / 2 equals the unordered pair sum.
        num = 0.5 * (w * (f - f.transpose(-2, -1)).unsqueeze(-1)).sum((-3, -2))
        den = 0.5 * (w.square() * n.unsqueeze(-1)).sum((-3, -2))
        terms.append(num / (1 + den.sqrt()))
    return t.stack(terms, -1)


class MotionRead(nn.Module):
    def __init__(self, arm, axes):
        super().__init__()
        if arm not in ("signed", "unsigned") or axes not in (1, 2):
            raise ValueError((arm, axes))
        self.arm = arm
        self.axes = axes
        self.projection = nn.Parameter(t.zeros(2, 7))
        self.coef = nn.Parameter(t.zeros(3))
        self.register_buffer("dt", t.arange(7)[:, None] + t.arange(12, -1, -1))
        self.register_buffer("age", t.arange(12, -1, -1).float())
        self.capture = False

    def forward(self, x, g, q, active, level):
        raw = x[..., -13:].masked_fill(~active[..., None], float("nan"))
        xy = g[..., :2] * 1000
        distance = (xy[:, None] - q[:, :, None, :2] * 1000).square().sum(-1)
        available = raw.isfinite().any(-1)
        ix = (
            distance.masked_fill(~available[:, None], float("inf"))
            .topk(16, largest=False)
            .indices
        )
        row = t.arange(len(x), device=x.device)[:, None, None]
        a = raw[row, ix]
        pos = xy[row, ix]
        ev = evidence(a, pos)[..., : self.axes, :]
        if self.arm == "unsigned":
            ev = ev.abs()
        gate = t.tanh((F.softplus(self.coef) * ev).sum(-1))

        # The time index is a reporting age, so positive motion transports the
        # source FORWARD by age + forecast lead, even at lead zero.
        dx = pos - q[:, :, None, :2] * 1000
        height = 3 * (g[..., 2][row, ix] - q[:, :, None, 2])
        visible = a.isfinite().flatten(-2)
        any_valid = visible.any(-1, keepdim=True)
        value = (
            (a.nan_to_num() * t.exp((height / 2.2).clamp(-1, 1))[..., None] - 80) / 45
        ).flatten(-2)
        b = dx.square().sum(-1)[:, :, None, :, None]
        shift = 18 * self.dt.float()[:, None, :]
        common = (
            -(b + shift.square()) / (2 * 45**2)
            - self.age / 4
            - height.abs()[:, :, None, :, None]
        )
        signed = (
            -dx[..., : self.axes].transpose(-1, -2)[:, :, :, None, :, None]
            * shift
            / 45**2
        )

        def read(score):
            logits = score.flatten(-2)
            ok = visible[:, :, None, None]
            weight = logits.masked_fill(~ok, -1e9).softmax(-1) * ok
            return (weight * value[:, :, None, None]).sum(-1)

        rp = read(common.unsqueeze(2) + signed)
        rm = read(common.unsqueeze(2) - signed)
        even = ((rp + rm) * 0.5).mean(2) - level
        half = (rp - rm) * 0.5
        odd = (gate[..., None] * half).mean(2)
        path = self.projection[0] * even + self.projection[1] * odd
        if self.capture:
            self.gate = gate.detach()
            self.even = (any_valid * even * self.projection[0]).detach()
            self.unit = (any_valid[:, :, None] * half * self.projection[1]).detach()
            self.odd = (any_valid * odd * self.projection[1]).detach()
        return any_valid * path


class Joint(nn.Module):
    """All heads and the motion path are trained together under the same loss."""

    def __init__(self, backbone, arm, axes):
        super().__init__()
        self.base = native(backbone, "base")
        self.motion = MotionRead(arm, axes)

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        mu, level, params = self.base(x, g, q, active, issue, None, intervention)
        self.penalty = self.base.penalty
        return mu + self.motion(x, g, q, active, level), level, params


def make(backbone, arm, axes=1):
    if arm == "native":
        return native(backbone, "base")
    return Joint(backbone, arm, axes)
