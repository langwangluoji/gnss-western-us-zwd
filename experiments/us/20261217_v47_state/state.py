"""Causal readout over precomputed blind forecasts; no station identifiers."""

import torch as t
from torch import nn

arms = ["direct", "state", "graph", "cov", "joint", "instant"]


class Update(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in arms
        self.arm = arm
        self.net = nn.Sequential(
            nn.Linear(28, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 35),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        # [samples, ordered hours, features]. Input references have already arrived.
        base = x[..., :7]
        scale = x[..., 7:14]
        previous = t.stack([(x[..., 15] - base[..., 0]) / 10, x[..., 16] / 15], -1)
        graph = t.cat([x[..., 17:21] / 10, x[..., 21:22]], -1)
        covariance = t.stack([x[..., 22] / 10, x[..., 23]], -1)
        if self.arm == "direct":
            previous = previous * 0
        if self.arm not in ("graph", "joint", "instant"):
            graph = graph * 0
        if self.arm not in ("cov", "joint", "instant"):
            covariance = covariance * 0
        features = t.cat(
            [(base - 80) / 50, scale / 15, previous, graph, covariance, x[..., 24:]], -1
        )
        local, logsd, gate, adapt, trust = self.net(features).chunk(5, -1)
        local = 5 * local.tanh()
        logsd = 0.4 * logsd.tanh()
        gate = 0.8 * (gate - 1).sigmoid()
        adapt = adapt.tanh() * 0.20
        trust = 0.5 * trust.tanh()
        if self.arm in ("direct", "instant"):
            gate = gate * 0
            adapt = adapt * 0
        # Carry only the correction to the previous h1 mean and log-scale.
        # The uncorrected h1 at t-1 is already represented by previous.
        delta = t.zeros_like(local[:, 0, 0])
        uncert = t.zeros_like(delta)
        means = []
        logs = []
        for j in range(x.shape[1]):
            means.append(delta)
            logs.append(uncert)
            d = local[:, j, 1] + gate[:, j, 1] * delta * (1 - trust[:, j, 1] * uncert)
            uncert = logsd[:, j, 1] + adapt[:, j, 1] * uncert
            delta = d
        old = t.stack(logs, 1)[..., None]
        mean = base + local + gate * t.stack(means, 1)[..., None] * (1 - trust * old)
        sd = scale * (logsd + adapt * old).exp()
        return mean, sd
