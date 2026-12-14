"""Mean-only prototype. One station layout per batch; any subset of h0..F6."""

import math
import torch
from torch import nn
from .v3 import mlp, masked_weights

ARMS = {
    # split readout, weather, adaptive memory, terrain messages
    "local_memory": (0, 0, 1, 0),
    "gnss_memory": (1, 0, 1, 0),
    "single": (0, 0, 0, 0),
    "split": (1, 0, 0, 0),
    "tp": (1, 1, 0, 0),
    "memory": (1, 1, 1, 0),
    "terrain": (1, 1, 0, 1),
    "full": (1, 1, 1, 1),
}


class ScaleGraph(nn.Module):
    def __init__(self, arm, w=32):
        super().__init__()
        self.split, self.weather, self.memory, self.terrain = ARMS[arm]
        self.z = mlp(2, 16, w)
        self.tp = nn.ModuleList([mlp(2, 16, w) for _ in range(2)])
        self.site = nn.Linear(8, w)
        self.clock = nn.Linear(5, w)
        self.position = nn.Parameter(torch.randn(11, w) * 0.05)
        self.select = nn.Linear(w, w)
        self.edge = mlp(3, 12, 1)
        self.state = nn.Linear(w, 1)
        self.message = mlp(2 * w, w, w)
        self.region = mlp(2 * w, w, 1)
        self.local = mlp(2 * w, w, 1)
        self.register_buffer(
            "age",
            torch.tensor(
                [0, 1.5, 4, 8.5, 17.5, 35.5, 71.5, 131.5, 251.5, 419.5, 611.5]
            ),
        )

    def forward(self, x, site, query, edge, issue, h, diagnostics=False):
        # x: B,S,11,3,2. h: one lead per batch item. Read only issue-time information.
        if x.shape[-3:] != (11, 3, 2):
            raise ValueError("Expected causal summaries with three variable slots")
        day = issue.remainder(24).float() * math.tau / 24
        year = issue.remainder(8766).float() * math.tau / 8766
        time = self.clock(
            torch.stack([day.sin(), day.cos(), year.sin(), year.cos(), h / 6], -1)
        )
        base = self.site(site)[None] + time[:, None]
        valid = x[..., 0, 1] > 0
        active = valid.any(-1)
        z = self.z(x[..., 0, :])
        if self.weather:
            a = torch.stack(
                [net(x[..., k + 1, :]) for k, net in enumerate(self.tp)], -2
            )
            alpha = masked_weights(
                (a * z.unsqueeze(-2)).sum(-1) / math.sqrt(z.size(-1)), x[..., 1:, 1] > 0
            )
            z = z + (a * alpha[..., None]).sum(-2)
        z = z + self.position
        logits = -self.age.log1p() / 2
        if self.memory:
            context = self.select(z[:, :, 0] + base)
            logits = logits + (context.unsqueeze(-2) * z).sum(-1) / math.sqrt(
                z.size(-1)
            )
        wt = masked_weights(logits.expand_as(valid), valid)
        nodes = base + (z * wt[..., None]).sum(-2) + z[:, :, 0] * valid[:, :, :1]
        dist = torch.cdist(site[:, :2], site[:, :2]) * 1000
        mask = active[:, None] & ~torch.eye(
            len(site), dtype=torch.bool, device=x.device
        )
        score = (-dist / 100)[None].expand_as(mask)
        if self.terrain:
            score = (
                score
                + self.edge(edge).squeeze(-1)
                * edge[..., 2]
                * self.state(nodes).sigmoid()
            )
        neighbor = masked_weights(score, mask) @ nodes
        nodes = nodes + self.message(torch.cat([nodes, neighbor - nodes], -1))
        d = torch.cdist(query[:, :2], site[:, :2]) * 1000

        def pool(km):
            weights = masked_weights(
                (-d / km)[None].expand(len(x), -1, -1), active[:, None]
            )
            return weights @ nodes

        near, broad = pool(25), pool(150)
        q = self.site(query)[None] + time[:, None]
        bg = self.region(torch.cat([q, broad if self.split else near], -1)).squeeze(-1)
        fine = self.local(
            torch.cat([q, near - broad if self.split else near], -1)
        ).squeeze(-1)
        mu = bg + fine
        return (mu, bg, fine, wt) if diagnostics else mu


def forecast(net, x, site, query, edge, issue, leads):
    """Normalized ZWD, [origin, query, lead]. Preserve order and repeated leads."""
    if not leads or any(h not in range(7) for h in leads):
        raise ValueError("Expected integer hours 0..6")
    return torch.stack(
        [net(x, site, query, edge, issue, torch.full_like(issue, h)) for h in leads], -1
    )
