from dual import Dual
import torch as t
from torch import nn


class Shared(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.logits = nn.Parameter(t.zeros(4), requires_grad=arm == "dualshared")
        if arm != "dualshared":
            with t.no_grad():
                self.logits.fill_(-1e4)
                self.logits[[24, 72, 168, 336].index(int(arm[4:]))] = 0

    def forward(self, x):
        return self.logits.expand(*x.shape[:-1], 4)


class Duration(Dual):
    def __init__(self, arm):
        super().__init__("dualauto")
        self.long.gate = Shared(arm)
        self.limit = 336 if arm == "dualshared" else int(arm[4:])

    def forward(self, x, *args):
        return super().forward(
            x.masked_fill(self.long.age >= self.limit, float("nan")), *args
        )
