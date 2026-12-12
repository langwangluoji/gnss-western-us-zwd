"""Opt-in pure ZWD evolution mechanisms, no changes to the v2.4 state."""
import torch
from torch import nn
from .v24 import HybridField, gate_context
from .sobolev import mean_objective, pair_difference_loss


def trends(tokens, mask):
    # -25 is the three-hour token ending at t-24, not a single hour.
    x = tokens[..., [-1, -2, -4, -7, -13, -25], :2]
    valid = torch.isfinite(x).all(-1) & (x[..., 1] > 0) & mask[..., None]
    ok = valid[..., :1] & valid[..., 1:]
    delta = x[..., :1, 0] - x[..., 1:, 0]
    return torch.cat([torch.where(ok, delta, 0.), torch.where(ok, x[..., 1:, 1], 0.)], -1)


def residual_block(inputs, outputs):
    block = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, outputs))
    nn.init.zeros_(block[-1].weight)
    nn.init.zeros_(block[-1].bias)
    return block


class EvolutionField(HybridField):
    def __init__(self, mechanisms, **kwargs):
        super().__init__(**kwargs)
        width = self.input.out_features
        self.trend = residual_block(10, width) if 'm1' in mechanisms else None
        self.motion = residual_block(2*width+1, 2) if 'm2' in mechanisms else None

    def station_history(self, obs):
        z = super().station_history(obs)
        if self.trend is None:
            return z
        delta = self.trend(trends(obs.tokens, obs.station_mask))
        last = z[:, :, -1] + delta * obs.station_mask[..., None]
        return torch.cat([z[:, :, :-1], last.unsqueeze(2)], 2)

    def decode_queries(self, hidden, memory, qg, mg, mv, obs, encoded, lead):
        if self.motion is None:
            return super().decode_queries(hidden, memory, qg, mg, mv, obs, encoded, lead)
        lat = self.decode(hidden, memory, qg, mg, mv)
        hours = lead.unsqueeze(-1)
        velocity = self.motion(torch.cat([hidden, lat, hours/6], -1)).tanh()
        source = torch.cat([qg[..., :2] - .06*hours*velocity, qg[..., 2:]], -1)
        stations = torch.cat([encoded[:, :, -1], self.null.expand(len(hidden), -1, -1)], 1)
        geo = torch.cat([obs.geometry, torch.zeros_like(obs.geometry[:, :1])], 1)
        valid = torch.cat([obs.station_mask, ~obs.station_mask.any(-1, keepdim=True)], 1)
        pt = self.decode_point(hidden, stations, source, geo, valid)
        context = gate_context(qg, obs.geometry, obs.station_mask, lead)
        g = self.gate(torch.cat([pt, lat, context], -1)).sigmoid()
        self.last_gate = g.detach()
        return g*pt + (1-g)*lat

    def forward(self, obs, req):
        p = super().forward(obs, req)
        p.model_version = 'ground-field-v2.6'
        return p


def mixed_objective(prediction, target, mask, geometry, spatial_weight=.25):
    if prediction.shape[-1] != 7:
        raise ValueError('Mixed supervision requires ordered h0 to F6')
    base = mean_objective(prediction, target, mask, geometry, spatial_weight)
    valid = mask & torch.isfinite(target)
    residual = prediction - torch.where(valid, target, 0.)
    hourly = valid[..., 1:] & valid[..., :-1]
    time = residual.diff(dim=-1)[hourly].square().sum()/hourly.sum().clamp_min(1)
    error = residual[..., -1:] - residual[..., :1]
    both = valid[..., -1:] & valid[..., :1]
    cross = pair_difference_loss(error, torch.zeros_like(error), both, geometry)
    return base + .05*time + .1*cross
