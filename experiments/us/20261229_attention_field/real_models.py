"""Target-conditioned temporal selection at the final 64-neighbour spatial read.

No device setup or data import. Use make("111" or "attention", "base"/"C"/"D").
Inputs: x [B,S>=64,337] ZWD in mm, missing=NaN, g [B,S,8] and q [B,Q,8]
projected geometry (horizontal coordinates in 1000 km, heights in 3 km),
active [B,S] bool, issue [B] int64 Unix hours. The mean in mm is 45*mu+80.
"""

import hashlib
import math
import sys
from pathlib import Path
from types import ModuleType

import torch as t
from torch import nn

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "20261225_field_learning"
sys.path.insert(0, str(PARENT))
from portable import collect  # noqa: E402

BACKBONES = ("attention", "111")
ARMS = tuple(f"{b}_{v}" for b in BACKBONES for v in ("C", "D"))
LAGS = (0, 1, 2, 3, 6, 12, 24)


def export():
    """Keep legacy code immutable, as in 20261227_architecture_refinement."""
    source = collect().decode("utf8")

    def patch(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError(f"Recheck archived read at {old!r}")
        source = source.replace(old, new)

    # In graph 111 the first prior read has scalar logits. Only the current
    # learned read has both tensor logits and an injected node_update.
    anchor = "            agg = (w.unsqueeze(-2) @ value[:, :, None]).squeeze(-2).flatten(-2)"
    patch(
        anchor,
        """            extra = (hasattr(self, 'history_read') and
                     isinstance(logits, t.Tensor) and self.node_update is not None)
            if extra:
                w = self.history_read.spatial(w)
"""
        + anchor
        + """
            if extra:
                agg = agg + self.history_read(x, g, q, active, issue, idx, w)""",
    )
    patch(
        "    def forward(self, h, q, edges, level):",
        "    def forward(self, h, q, edges, level, history=None):",
    )
    anchor = (
        "        message = (prob @ values).transpose(2, 3).reshape(b, n, length, 96)"
    )
    patch(
        anchor,
        """        if history is not None:
            selector, data = history
            prob = selector.spatial(prob.transpose(2, 3)).transpose(2, 3)
"""
        + anchor
        + """
        if history is not None:
            message = message + selector(*data, idx, prob.transpose(2, 3))""",
    )
    patch(
        "        for block in self.layers:\n            state = block(h, state, edges, adjusted)",
        """        for block in self.layers:
            history = None
            if block is self.layers[-1] and hasattr(self, 'history_read'):
                history = (self.history_read, (x, g, q, active, issue))
            state = block(h, state, edges, adjusted, history)""",
    )
    return source.encode("utf8")


source = export()
core_sha256 = hashlib.sha256(source).hexdigest()
core = ModuleType("query_time_field")
exec(compile(source, "<query_time_field>", "exec"), core.__dict__)


class HistoryRead(nn.Module):
    """One scalar history value per reference, injected through a zero projection.

    The learned station query and lag keys are shared in form by C and D. Only
    D adds a fixed code of the source-target offset, distance, height and lead.
    """

    def __init__(self, variant, heads, chunk=64):
        super().__init__()
        if variant not in ("C", "D") or chunk < 1:
            raise ValueError((variant, chunk))
        self.variant = variant
        self.chunk = chunk
        self.key = core.mlp(4, 16, 5)
        self.station = core.mlp(14, 16, 5)
        self.gate = nn.Parameter(t.zeros(heads, 96 // heads))
        self.register_buffer("lags", t.tensor(LAGS))
        self.register_buffer("lead", t.arange(7).float() / 6)
        # Optional paired diagnostics, off during all training.
        self.capture = False
        self.swap = None
        self.duplicate = None
        self.repeat_shared = False

    def spatial(self, w):
        """Count an identical key/value m times without displacing a neighbour."""
        if self.duplicate is None:
            return w
        rank, copies, *split = self.duplicate
        if not 0 <= rank < w.shape[-1] or copies < 1:
            raise ValueError(self.duplicate)
        mass = t.ones_like(w)
        mass[..., rank] = copies * (1.0 / copies if split and split[0] else 1.0)
        repeated = w * mass
        return repeated / repeated.sum(-1, keepdim=True).clamp_min(1e-9)

    def encode(self, x, g, active, issue):
        raw = x.index_select(2, x.size(2) - 1 - self.lags)
        ok = active.unsqueeze(-1) & raw.isfinite()
        z = t.where(ok, (raw - 80) / 45, 0.0)
        count = ok.sum(-1, keepdim=True)
        avg = z.sum(-1, keepdim=True) / count.clamp_min(1)
        time = core.clock(issue).unsqueeze(1).expand(-1, g.size(1), -1)
        station = self.station(t.cat([g, time, avg, count / len(LAGS)], -1))
        lag = self.lags.float().expand_as(z)
        keys = self.key(t.stack([z, z - avg, lag / 24, lag.log1p() / math.log(25)], -1))
        scores = (keys * station.unsqueeze(-2)).sum(-1)
        return z, ok, keys, scores

    def temporal(self, packed, g, q, idx):
        z, ok, keys, scores = packed
        valid = core.take(ok, idx).unsqueeze(2)
        logits = core.take(scores, idx)
        if self.variant == "D":
            offsets = core.take(g[..., :3], idx) - q[:, :, None, :3]
            xy = offsets[..., :2] * 1000
            d = xy.norm(dim=-1, keepdim=True)
            code = t.cat([xy / (d + 10), (d / 25).log1p() / 4, offsets[..., 2:3]], -1)
            key = core.take(keys, idx)
            logits = logits + (key[..., :4] * code.unsqueeze(-2)).sum(-1)
            logits = (
                logits.unsqueeze(2)
                + key[..., 4].unsqueeze(2) * self.lead[:, None, None]
            )
        else:
            logits = logits.unsqueeze(2).expand(-1, -1, 7, -1, -1)
        prob = core.normalize(logits / math.sqrt(5), valid)
        if self.swap is not None:
            # Only valid on paired samples with identical candidates and masks.
            if not t.equal(idx, idx[self.swap]) or not t.equal(valid, valid[self.swap]):
                raise ValueError(
                    "Paired temporal intervention requires matching support"
                )
            prob = prob[self.swap]
        return prob

    def forward(self, x, g, q, active, issue, idx, spatial):
        packed = self.encode(x, g, active, issue)
        z, ok, _, scores = packed
        if self.variant == "C" and not (
            self.capture or self.repeat_shared or self.swap is not None
        ):
            # Cache one scalar per station and share across all targets/leads.
            p = core.normalize(scores / math.sqrt(5), ok)
            value = core.take((p * z).sum(-1), idx).unsqueeze(2)
        else:
            values, weights = [], []
            for i in range(0, q.size(1), self.chunk):
                ids = idx[:, i : i + self.chunk]
                prob = self.temporal(packed, g, q[:, i : i + self.chunk], ids)
                values.append((prob * core.take(z, ids).unsqueeze(2)).sum(-1))
                if self.capture:
                    weights.append(prob.detach())
            value = t.cat(values, 1)
            if self.capture:
                self.last_weights = t.cat(weights, 1)
                self.last_indices = idx.detach()
                self.last_space = spatial.detach()
        # Linear projection commutes with per-head spatial averaging. Keeping
        # the projection last avoids materializing a [B,Q,7,64,96] value bank.
        by_head = (spatial * value.unsqueeze(-2)).sum(-1)
        return (by_head.unsqueeze(-1) * self.gate).flatten(-2)


def make(backbone, variant, chunk=64):
    if backbone not in BACKBONES or variant not in ("base", "C", "D"):
        raise ValueError((backbone, variant))
    model = core.Experiment("111") if backbone == "111" else core.AttentionField()
    if variant != "base":
        model.history_read = HistoryRead(variant, 8 if backbone == "111" else 6, chunk)
    return model


def make_arm(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return make(*arm.split("_"))
