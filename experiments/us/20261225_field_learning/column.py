"""A finite-column decoder for fixed horizontal position and terrain.

Only the relative station-to-grid offset enters the last exponential. All
latent features and the adaptive scale are evaluated at the grid height.
"""

import math

import torch as t
from torch import nn
from torch.nn import functional as F
from inductive import net

TAGS = ("column_fixed", "column_adaptive")


def ground(q):
    """At constant topography, z_grid/3 = z_station/3 - delta_z/3 (heights in km)."""
    return t.cat(
        [
            q[..., :2],
            q[..., 2:3] - q[..., 6:7] / 3.0,
            q[..., 3:6],
            q[..., 6:7] * 0,
            q[..., 7:],
        ],
        -1,
    )


def raise_site(q, metres):
    result = q.clone()
    result[..., 2] += metres / 3000.0
    result[..., 6] += metres / 1000.0
    return result


class Column(net.Model):
    def __init__(self, tag):
        super().__init__("joint")
        if tag not in TAGS:
            raise ValueError(tag)
        self.adaptive = tag == "column_adaptive"
        self.scale_model = nn.Sequential(
            nn.LayerNorm(312), nn.Linear(312, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.scale_model[-1].weight)
        nn.init.constant_(self.scale_model[-1].bias, math.log(2.0 / 3.0))

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        at_grid = ground(q)
        mu, base, (s, r, f) = super().forward(x, g, at_grid, active, issue, None)
        raw = self.scale_model(self.context).squeeze(-1)
        length = 1.0 + 3.0 * raw.sigmoid() if self.adaptive else raw * 0.0 + 2.2
        self.column_height = length
        factor = (-q[..., 6:7] / length).exp()
        anchor = F.softplus(45.0 * mu + 80.0)
        # The same positive scalar transforms all quantile differences at
        # each lead. A positive mean does not truncate a Gaussian law.
        self.column_anchor = anchor
        return (anchor * factor - 80.0) / 45.0, base, (s * factor, r, f)
