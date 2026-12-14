"""Station time encoders for the v3 graph. ZWD only."""

import torch
from torch import nn
from torch.nn import functional as F
from gnss_field.ground_field.v3 import (
    TimeEncoder,
    window_tokens,
    masked_weights,
    StationGraphField,
)


class EvolutionTime(TimeEncoder):
    def __init__(self, width, cross):
        super().__init__(width, False)
        self.cross = cross
        if cross:
            self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        else:
            del self.layers
            self.filters = nn.ModuleList(
                nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4)
            )
            self.gru = nn.GRU(width, width, batch_first=True)

    def forward(self, obs, geo, lead, mean, std, windows, adaptive):
        states, masks, quality = [], [], []
        for length in windows:
            tok, active = window_tokens(obs.values, obs.issue, length, mean, std)
            b, s, t, _ = tok.shape
            x = (self.zwd(tok) + geo[:, :, None]).flatten(0, 1)
            if self.cross:
                causal = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
                for layer in self.layers:
                    x = layer(x, src_mask=causal)
                query = x[:, -1:] + lead[None]
                y = self.read(query, x, x, need_weights=False)[0] + x[:, -1:]
            else:
                v = x.transpose(1, 2)
                local = (
                    sum(
                        F.silu(conv(F.pad(v, (2 * conv.dilation[0], 0))))
                        for conv in self.filters
                    )
                    / 3
                )
                y = self.gru(x + local.transpose(1, 2))[0][:, -1:].expand(
                    -1, len(lead), -1
                )
            states.append(self.norm(y).reshape(b, s, len(lead), -1).transpose(1, 2))
            masks.append(active & obs.station_mask)
            quality.append(torch.stack([tok[..., 1].mean(2), tok[:, :, -1, 2]], -1))
        a = torch.stack(states, -2)
        valid = torch.stack(masks, -1)
        stats = torch.stack(quality, 2)[:, None].expand(*a.shape[:-1], 2)
        l = lead[None, :, None, None].expand_as(a)
        scores = self.select(torch.cat([a, l, stats], -1)).squeeze(-1)
        weights = masked_weights(
            scores if adaptive else torch.zeros_like(scores), valid[:, None]
        )
        return (weights[..., None] * a).sum(-2), valid.any(-1), weights


class EvolutionField(StationGraphField):
    def __init__(self, *args, cross=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.time = EvolutionTime(self.lead.embedding_dim, cross)
