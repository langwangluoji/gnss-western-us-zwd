"""Terrain-aware station graph. Layout geometry is shared within a batch."""

import math
import torch
from torch import nn
from .v3 import mlp, masked_weights
from .v32 import ScaleGraph


def geometry(g, q, profiles):
    delta = q[:, None, :2] - g[None, :, :2]
    km = delta.norm(dim=-1) * 1000
    return km, profiles


def axis_features(p):
    # East and north gradients on the middle patch. Double-angle minor axis.
    x, y = p[:, 1, 1], p[:, 1, 2]
    xx, yy, xy = [z.mean((-2, -1)) for z in (x * x, y * y, x * y)]
    return torch.stack([yy - xx, -2 * xy], -1) / (xx + yy + 1e-7)[:, None]


def directional(g, q, path, axis):
    delta = q[:, None, :2] - g[None, :, :2]
    norm = delta.norm(dim=-1).clamp_min(1e-6)
    x, y = (delta / norm[..., None]).unbind(-1)
    a, b = axis[:, None].unbind(-1)
    slope = (q[:, None, 2] - g[None, :, 2]) * 3 / norm
    return torch.cat(
        [
            path[..., 3:],
            torch.stack(
                [
                    a * (x * x - y * y) + b * 2 * x * y,
                    b * (x * x - y * y) - a * 2 * x * y,
                    (a * a + b * b).sqrt().expand_as(norm),
                    slope.clamp(-3, 3),
                ],
                -1,
            ),
        ],
        -1,
    )


class TerrainGraph(ScaleGraph):
    def __init__(self, options):
        super().__init__("memory" if options[0] else "gnss_memory")
        _, self.ss, self.sq, self.patches, self.direction, self.routing = options
        layers = []
        for a, b, stride in [(5, 16, 1), (16, 32, 2), (32, 32, 2)]:
            layers.extend(
                [nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(4, b), nn.SiLU()]
            )
        self.encoder = nn.Sequential(*layers)
        self.route = mlp(66, 16, 1)
        self.path_bias = nn.ModuleList([mlp(3, 12, 4) for _ in range(2)])
        self.axis_bias = nn.ModuleList([mlp(9, 12, 4) for _ in range(2)])
        self.src = nn.Linear(32, 4)
        self.dst = nn.Linear(32, 4)
        self.mix = mlp(96, 32, 3)
        self.embed = nn.Linear(32, 32, bias=False)

    def encode(self, p):
        n = len(p)
        z = self.encoder(p.flatten(0, 1))
        m = nn.functional.interpolate(
            p[:, :, 4:5].flatten(0, 1), size=z.shape[-2:], mode="area"
        )
        z = ((z * m).sum((-1, -2)) / m.sum((-1, -2)).clamp_min(1)).view(n, 3, 32)
        return z, p[:, :, 4].mean((-1, -2)) > 0.49, p[:, :, 3].mean((-1, -2))

    def scales(self, codes, state, dist):
        z, ok, relief = codes
        if self.routing == "adaptive":
            a, b = torch.broadcast_tensors(state[:, :, None], z[None])
            density = dist.log1p()[:, :, None, None].expand(*a.shape[:-1], 1)
            rough = relief[None, :, :, None].expand_as(density)
            logits = self.route(torch.cat([a, b, density, rough], -1)).squeeze(-1)
        else:
            logits = torch.zeros_like(relief)[None]
        w = masked_weights(logits, ok[None])
        return self.embed((w[..., None] * z[None]).sum(2))

    def bias(self, edges, mode, n, source, dest):
        if mode == "off":
            return 0.0
        dense, old, angle = edges
        e = old if mode == "33" else dense[..., :3]
        valid = e[..., 2:3]
        b = self.path_bias[n](e) * valid
        if self.direction == "off":
            return b.permute(2, 0, 1)[None]
        d = self.axis_bias[n](angle) * valid
        if self.direction == "static":
            return (b + d).permute(2, 0, 1)[None]
        gate = torch.sigmoid(self.src(source)[:, None] + self.dst(dest)[:, :, None])
        return (b[None] + d[None] * gate).movedim(-1, 1)

    def forward(self, x, site, query, edge, issue, h, diagnostics=False):
        # Only the five bins ending at 24 hours are visible.
        x = x[:, :, :5]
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
        z = z + self.position[:5]
        logits = (self.select(z[:, :, 0] + base).unsqueeze(-2) * z).sum(-1) / math.sqrt(
            z.size(-1)
        ) - 0.5 * self.age[:5].log1p()
        wt = masked_weights(logits, valid)
        nodes = base + (z * wt[..., None]).sum(-2) + z[:, :, 0] * valid[:, :, :1]
        ds, dq, es, eq, p = edge
        sd = ds[None].masked_fill(~active[:, None], torch.inf)
        qd = dq[None].masked_fill(~active[:, None], torch.inf)

        def nearest(d):
            return d.amin(-1).clamp_max(2000)

        def mask(d, k):
            return d.isfinite() & (
                d <= d.kthvalue(min(k, d.shape[-1]), dim=-1, keepdim=True).values
            )

        def read(d, k, scale, offset):
            weights = masked_weights(-d[:, None] / scale + offset, mask(d, k)[:, None])
            values = nodes.unflatten(-1, (4, 8)).transpose(1, 2)
            return (weights @ values).transpose(1, 2).flatten(-2)

        if self.patches:
            codes = self.encode(p)
            nodes = nodes + self.scales(
                tuple(v[: len(site)] for v in codes), nodes, nearest(sd)
            )
        neighbor = read(sd, 96, 100, self.bias(es, self.ss, 0, nodes, nodes))
        nodes = nodes + self.message(torch.cat([nodes, neighbor - nodes], -1))
        q = self.site(query)[None] + time[:, None]
        context = q + read(qd, 96, 100, 0.0)
        if self.patches:
            q = q + self.scales(
                tuple(v[len(site) :] for v in codes), context, nearest(qd)
            )
        bias = self.bias(eq, self.sq, 1, nodes, context)
        fine, mid, broad = [
            read(qd, k, scale, bias) for k, scale in [(8, 25), (32, 65), (96, 150)]
        ]
        gates = self.mix(torch.cat([q, mid - broad, fine - mid], -1)).softmax(-1)
        local = (torch.stack([fine, mid, broad], -2) * gates[..., None]).sum(-2)
        bg = self.region(torch.cat([q, broad], -1)).squeeze(-1)
        residual = self.local(torch.cat([q, local - broad], -1)).squeeze(-1)
        mu = bg + residual
        return (mu, bg, residual, wt) if diagnostics else mu
