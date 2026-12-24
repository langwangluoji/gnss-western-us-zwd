"""Lead-specific predictions from pooled channels and a local reference neighbourhood."""

import numpy as np
import torch
from torch import nn

from learn_data import SIGNAL, GEOM
from bank import NCHAN
from neural import HIST, NCOL, Response, criterion

SHORT = (
    "aggregate",
    "fixed",
    "location",
    "adaptive",
    "no_prev",
    "adaptive_radial",
    "adaptive_daily",
)
GRUS = ("gru", "gru_recent", "gru_today")
EDGE = set(SHORT) - {"aggregate"}
R = 48
DAY = np.r_[0:NCHAN]
HOURS = np.r_[10 * NCHAN : HIST]
CTX = np.r_[HIST : HIST + 8, HIST + 18 : NCOL]
VALUE = np.r_[DAY, HOURS]


def base_coeff(xcov, xy, kind):
    """Standardized response of the near field. The day and hour penalties match the first study."""
    ix = DAY if kind == "adaptive_daily" else VALUE
    if kind == "adaptive_radial":
        ix = ix[ix % NCHAN < 6]
    reg = np.diag(np.where(ix < NCHAN, 0.015, 0.005))
    weight = np.zeros((len(VALUE), 7), "f4")
    keep = np.isin(VALUE, ix)
    weight[keep] = np.linalg.solve(xcov[np.ix_(keep, keep)] + reg, xy[keep, :7])
    return weight


def edge_tensors(d, device):
    return (
        torch.as_tensor(d["ids"], dtype=torch.long, device=device),
        torch.as_tensor(d["coords"], dtype=torch.float32, device=device),
        torch.as_tensor(d["values"], dtype=torch.float32, device=device),
    )


def gather(edge, ij):
    ids, geometry, signal = edge
    rows, cols = ij.unbind(-1)
    return geometry[cols], signal[rows[:, None], ids[cols]]


class Neighbourhood(nn.Module):
    """Four normalized kernels with a bounded conditional change of log weight."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("range", torch.tensor([30.0, 75.0, 150.0, 300.0]))
        self.register_buffer("vertical", torch.tensor([0.90, 0.45, 0.25, 0.0]))
        self.register_buffer("channels", torch.tensor([1, 2, 3, 4, 5, 6]))
        if kind != "fixed":
            self.score = nn.Sequential(
                nn.Linear(len(GEOM) + len(SIGNAL) + 6, 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 4, bias=False),
            )
            nn.init.zeros_(self.score[-1].weight)

    def forward(self, x, geometry, signals, debug=False):
        valid = signals[..., 0] > 0.5
        # Keep all observations and geometry matched between learned and fixed weighting.
        if self.kind in ("no_prev", "adaptive_daily"):
            signals = signals.clone()
            signals[..., 6] = 0
            signals[..., 8] = 0
        if self.kind == "adaptive_daily":
            signals[..., 2:6] = 0
            signals[..., 7] = 0
        km = torch.expm1(geometry[..., 2:3]) * 35.0
        logits = -km / self.range - geometry[..., 4:5] * self.vertical
        value = signals.index_select(2, self.channels)
        if self.kind != "fixed":
            near = torch.cat([x[:, 0:1], x[:, 140:196:14], x[:, 14:15]], 1)
            if self.kind in ("no_prev", "adaptive_daily"):
                near = near.clone()
                near[:, -1] = 0
            if self.kind == "adaptive_daily":
                near[:, 1:5] = 0
            diff = value - near[:, None]
            if self.kind == "location":
                signals = torch.zeros_like(signals)
                diff = torch.zeros_like(diff)
            if self.kind == "adaptive_radial":
                geometry = geometry.clone()
                geometry[..., :2] = 0
            feat = torch.cat((geometry, signals, diff), 2).clamp(-5.0, 5.0)
            logits = logits + 3.0 * torch.tanh(self.score(feat))
        # A reference with a missing issue-day mean is absent from every head.
        weight = (
            torch.softmax(logits.masked_fill(~valid[..., None], -1.0e5), dim=1)
            * valid[..., None]
        )
        out = (weight.transpose(1, 2) @ value).flatten(1)
        return (out, weight) if debug else out


class Early(nn.Module):
    def __init__(self, kind, w):
        super().__init__()
        self.kind = kind
        assert kind in SHORT
        use = kind in EDGE
        if use:
            self.pool = Neighbourhood(kind)
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))
        self.register_buffer("index", torch.tensor(VALUE))
        self.register_buffer("ctx", torch.tensor(CTX))
        fmask = np.ones(len(VALUE), dtype="f4")
        if kind == "adaptive_daily":
            fmask[len(DAY) :] = 0
        if kind == "adaptive_radial":
            fmask[VALUE % NCHAN >= 6] = 0
        self.register_buffer("fmask", torch.tensor(fmask))
        n = len(VALUE) + (4 * 6 if use else 0)
        self.obs = nn.Linear(n, R, bias=False)
        self.gate = nn.Linear(n + len(CTX), R)
        self.drop = nn.Dropout(0.10)
        self.pred = nn.Linear(R, 7, bias=False)
        nn.init.zeros_(self.pred.weight)

    def forward(self, x, edge=None):
        a = x.index_select(1, self.index) * self.fmask
        base = a @ self.w
        if self.kind in EDGE:
            a = torch.cat([a, self.pool(x, *edge)], dim=1)
        u = torch.cat([a, x.index_select(1, self.ctx)], dim=1)
        return base + self.pred(self.drop(self.obs(a) * torch.tanh(self.gate(u))))


class Memory(nn.Module):
    """Same parameter and time dimensions, one intervention before the encoder."""

    def __init__(self, kind, stats):
        super().__init__()
        assert kind in GRUS
        self.net = Response("gru", stats, rank=R)
        self.kind = kind
        mask = np.ones(NCOL, dtype="f4")
        if kind == "gru_recent":
            mask[6 * NCHAN : 10 * NCHAN] = 0.0
        if kind == "gru_today":
            mask[NCHAN : 10 * NCHAN] = 0.0
        self.register_buffer("mask", torch.from_numpy(mask))

    def forward(self, x, edge=None):
        return self.net(x * self.mask)


def objective(kind, p, y):
    return criterion(p, y, "gru" if kind in GRUS else "today_support_off")
