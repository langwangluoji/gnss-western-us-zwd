"""Advection of shared Gaussian features along the mean characteristic."""

import torch as t
from torch import nn
from dynamics import Process, risk, masked_avg, copula
from history import History


class Sequence(nn.Module):
    # All seven frames are available at issue time.
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(128, 96, 3, padding=1), nn.SiLU())
        self.rnn = nn.LSTM(96, 48, bidirectional=True, batch_first=True)
        self.attn = nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        h = self.rnn(self.conv(x.transpose(1, 2)).transpose(1, 2))[0]
        return ((self.attn(h).softmax(1) * h).sum(1, keepdim=True),)


class Transport(Process):
    def __init__(self, arm):
        super().__init__("h168", "joint")
        self.experiment = arm
        if arm.startswith("cnn"):
            self.cell = Sequence()
        self.sign = {"static": 0, "forward": 1, "reverse": -1, "cnnflow": 1}.get(
            arm, None
        )
        if self.sign is not None:
            rng = t.Generator().manual_seed(1216)
            self.register_buffer(
                "omega",
                t.randn(2, 2, 16, generator=rng)
                / t.tensor([35.0, 100.0])[:, None, None],
            )
            self.split = nn.Linear(18, 3)

    def forward(self, *args):
        pred, level, v = History.forward(self, *args)
        raw = self.head.raw
        sigma = 2 + 38 * raw[..., 0].sigmoid()
        rho = 0.97 * raw[..., 1].sigmoid()
        f = raw[..., 2:]
        f = f * (0.9 / (1 + f.square().sum(-1, keepdim=True))).sqrt()
        if self.sign is not None:
            # Fixed angular frequencies give a PSD kernel on departure points.
            xy = args[2][..., :2] * 1000
            departure = (
                xy[:, :, None]
                - self.sign * v[:, :, None] * self.leads[None, None, :, None]
            )
            phase = t.einsum("bnhi,kij->bnhkj", departure, self.omega)
            basis = t.cat([phase.cos(), phase.sin()], -1) / 4
            share = self.split(raw).softmax(-1).sqrt()
            f = t.cat(
                [
                    share[..., :1] * f,
                    (0.9**0.5 * basis * share[..., 1:, None]).flatten(-2),
                ],
                -1,
            )
        return pred, level, (sigma, rho, f)


def composite(pred, params, y, q):
    s, r, f = params
    z = 45 * (pred - y.nan_to_num()) / s
    km = (q[:, :, None, :2] - q[:, None, :, :2]).norm(dim=-1) * 1000
    m = y.isfinite()
    eligible = (km > 0) & (km <= 150) & m[:, :, 0, None] & m[:, None, :, 6]
    corr = f[:, :, 0] @ f[:, :, 6].transpose(1, 2)
    return risk(pred, params, y, q) + 0.25 * masked_avg(
        copula(z[:, :, 0, None], z[:, None, :, 6], corr), eligible
    )
