"""Optional route A2 inference wrapper for an existing calibrated Rank-64 field."""
from dataclasses import replace

import numpy as np
import torch
from torch import nn


class DistanceCalibratedField(nn.Module):
    """Postprocess the joint distribution while retaining every marginal."""

    def __init__(self, field, alpha=0.5, scale_km=250.0):
        super().__init__()
        if not 0 <= alpha < 1 or not 0 <= scale_km < float('inf'):
            raise ValueError('Invalid variance fraction or spatial scale')
        self.field = field
        self.alpha = alpha
        self.scale_km = scale_km
        omega = np.random.default_rng(20261212).standard_normal((2, 32))
        self.register_buffer('omega', torch.from_numpy(omega), persistent=False)

    def forward(self, obs, req):
        pred = self.field(obs, req)
        f, d = pred.factor, pred.diagonal_std
        if f.shape[-1] != 64:
            raise ValueError('Expected a calibrated Rank-64 field')
        norm = f.square().sum(-1)
        # Zero factors have no preferred orientation, so keep their noise intact.
        transfer = torch.where(norm > 0, self.alpha, 0.).to(f.dtype)
        denom = torch.where(norm > 0, norm, 1.)
        f = f * (1 + transfer * d.square() / denom).sqrt().unsqueeze(-1)
        if self.scale_km:
            xy = req.geometry[..., :2] * 1000
            phase = (xy.double() @ self.omega.to(device=f.device, dtype=torch.float64) / self.scale_km)
            phase = phase.to(f.dtype).repeat_interleave(len(req.leads), dim=1)
            c, s = phase.cos(), phase.sin()
            x, y = f[..., ::2], f[..., 1::2]
            f = torch.stack((c*x-s*y, s*x+c*y), -1).flatten(-2)
        return replace(pred, factor=f, diagonal_std=d * (1-transfer).sqrt(),
                       model_version=pred.model_version+'-distance')
