"""Two alternatives on the archived 111 graph, with no mixing coefficient."""
import hashlib
from pathlib import Path
import sys
from types import ModuleType

import torch as t
from torch import nn

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "20261227_gpt3_field"
sys.path.insert(0, str(PREVIOUS))
from climate import Calendar, ARCH, START, collect, digest, dump, read, table
from evaluate import calendar_data

WORK = HERE.parents[2] / "artifacts/ground_field_v2/gpt3_inputs"
ARMS = ("feature", "residual")
base = collect().decode()


def edited(*pairs):
    code = base
    for old, new in pairs:
        if code.count(old) != 1:
            raise ValueError("Unexpected 111 source: " + old)
        code = code.replace(old, new)
    return code


def module(name, source):
    m = ModuleType(name)
    m.core_hash = hashlib.sha256(source.encode()).hexdigest()
    exec(compile(source, "<" + name + ">", "exec"), m.__dict__)
    return m


# Projecting the extra columns separately preserves all inherited weights and biases.
feature_core = module("feature_111", edited(
    ("f = self.frame(raw) + geo[:, :, None] + long[:, :, None]",
     """clim = self.long.climate[..., -7:].masked_fill(~recent, 0)
        hidden = self.frame[0](raw) + self.recent_input(clim[..., None])
        f = self.frame[2](self.frame[1](hidden)) + geo[:, :, None] + long[:, :, None]"""),
    ("r = raw.flip(1)\n            if self.arm",
     """r = raw.flip(1)
            bg = F.pad(self.climate, (0, 0, 0, q.shape[1])).flatten(0, 1)
            bg = bg.masked_fill(~ok, 0).flip(1)
            if self.arm"""),
    ("a.append(project(patch.flatten(2)))",
     """column = self.history_inputs[len(a)](bg[:, left:right].reshape(len(z), -1, w))
                a.append(project(patch.flatten(2)) + column)"""),
    ("query = self.geo(q) + self.time(c)[:, None]",
     """climate_tokens = self.query_input(self.query_background[..., None])
        query = self.geo(q) + self.time(c)[:, None] + climate_tokens[:, :, 0]"""),
    ("control = t.cat([h, tok, times[:, None].expand(-1, n, -1, -1)], -1)",
     """tok = tok + climate_tokens
        control = t.cat([h, tok, times[:, None].expand(-1, n, -1, -1)], -1)""")
))

# The active full-graph paths now receive signed mm rather than absolute mm.
residual_core = module("residual_111", edited(
    ("((x.nan_to_num() - 80) / 45) * ok", "(x.nan_to_num() / 45) * ok"),
    ("((both.flatten(0, 1).nan_to_num() - 80) / 45) * ok",
     "(both.flatten(0, 1).nan_to_num() / 45) * ok"),
    ("obsnow = (x[..., -1].nan_to_num() - 80) / 45",
     "obsnow = x[..., -1].nan_to_num() / 45"),
    ("""lifted = (
            (45 * gather(z, idx) + 80)
            * t.exp((edge[..., 2] / gather(s, idx).squeeze(-1)).clamp(-1, 1))
            - 80
        ) / 45""",
     """lifted = gather(z, idx) * t.exp(
            (edge[..., 2] / gather(s, idx).squeeze(-1)).clamp(-1, 1)
        )""")
))
core_sha256 = hashlib.sha256((feature_core.core_hash + residual_core.core_hash).encode()).hexdigest()


def lookup(calendar, geo, issue, offsets):
    return calendar(geo.unsqueeze(-2), issue[:, None, None] + offsets)


def column(size, out):
    layer = nn.Linear(size, out, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class Feature(feature_core.Experiment):
    """Absolute ZWD. Background columns feed the encoder and per-lead queries."""
    def __init__(self, calendar):
        super().__init__("111")
        self.calendar = calendar
        self.register_buffer("back", t.arange(-335, 1), persistent=False)
        self.long.history_inputs = nn.ModuleList(
            column(w, 32) for _, _, w in self.long.bands)
        self.recent_input = column(1, 96)
        self.query_input = column(1, 96)

    def predict(self, x, g, q, active, i):
        self.long.climate = (lookup(self.calendar, g, i, self.back) - 80) / 45
        self.query_background = (lookup(self.calendar, q, i, self.leads) - 80) / 45
        return super().predict(x, g, q, active, i)


class Residual(residual_core.Experiment):
    """The graph only processes signed anomalies. Outer adapters convert units."""
    def __init__(self, calendar):
        super().__init__("111")
        self.calendar = calendar
        self.register_buffer("back", t.arange(-336, 1), persistent=False)

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        background = lookup(self.calendar, g, issue, self.back)
        anomaly = x - background
        r, level, params = super().forward(anomaly, g, q, active, issue)
        if intervention == "learn_residual":
            return r, level, params
        if intervention:
            raise ValueError("Unexpected intervention")
        offset = (lookup(self.calendar, q, issue, self.leads) - 80) / 45
        return r + offset, level + offset, params


def residual_batch(args, y, calendar):
    """Old target is (Y-80)/45. Train directly on (Y-B_query)/45."""
    target_bg = lookup(calendar, args[2], args[4], t.arange(7, device=y.device))
    return (*args, "learn_residual"), y - (target_bg - 80) / 45


def make(tag, calendar):
    return {"feature": Feature, "residual": Residual}[tag](calendar)
