from scale import Router
import torch as t
from torch import nn


class History(Router):
    def __init__(self, arm):
        super().__init__("omit")
        self.variant = arm
        self.length = int(arm[1:]) if arm.startswith("h") else 168
        self.register_buffer("hours_back", t.arange(167, -1, -1), persistent=False)
        if arm == "adaptive":
            self.gate = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 6))
            self.register_buffer("windows", t.tensor([1, 3, 6, 24, 72, 168]))

    def forward(self, x, g, q, active, issue, intervention=""):
        # Mask before age, pair availability, graph and long history pooling.
        x = x.masked_fill(self.hours_back >= self.length, float("nan"))
        if self.variant == "currentnet":
            active = active & x[:, :, -1].isfinite()
        if self.variant == "adaptive":
            ok = x.isfinite()
            z = x.nan_to_num()
            age = ok.flip(-1).float().argmax(-1)
            last = z.flip(-1).gather(-1, age[..., None])
            d = (
                z[:, :, -7:].diff(dim=-1).abs() * (ok[:, :, -7:-1] & ok[:, :, -6:])
            ).mean(-1)
            feat = t.cat(
                [
                    g,
                    last / 100,
                    ok.float().mean(-1, keepdim=True),
                    age[..., None] / 168,
                    d[..., None] / 10,
                ],
                -1,
            )
            prob = self.gate(feat).softmax(-1)
            weight = prob @ ((self.hours_back[None] < self.windows[:, None]).float())
            x = t.where(ok, last + (z - last) * weight, x)
        return super().forward(x, g, q, active, issue, intervention)
