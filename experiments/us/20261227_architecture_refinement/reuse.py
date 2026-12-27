"""Exact inference control for consecutive 111 issues, with unchanged station slots.

Load the original weights into Cached111().eval() outside inference_mode.
Call model(x,g,q,active,t)
to start a sequence and model(x_next,g,q,active,t+1,reuse=True) to roll it.
Restart without reuse after a gap, correction, layout or weight change.
"""

from types import ModuleType

import torch as t

from direction import collect

original = ModuleType("original_111")
exec(compile(collect(), "<original_111>", "exec"), original.__dict__)


class Cached111(original.Experiment):
    def __init__(self):
        super().__init__("111")
        self._previous = None

    def encode(self, *args):
        if self.node_update is None and self._reuse:
            # The old second pass and new first pass have identical inputs.
            # Bank.target (all queries blind), weights and mass are still current.
            self.ref_hidden, self.ref_last, age = self._station
            return self.ref_hidden, self.ref_last, age
        injected, last, age = super().encode(*args)
        if self.node_update is not None:
            # joint.Model.encode stores ref_hidden BEFORE adding node_update.
            self._station = self.ref_hidden, last, age
        return injected, last, age

    @t.no_grad()
    def forward(self, x, g, q, active, issue, *, reuse=False):
        if self.training or t.is_autocast_enabled(x.device.type):
            raise RuntimeError("Use eval mode and fixed precision for cached inference")
        if x.shape[-1] != 337 or issue.dtype != t.int64 or active.dtype != t.bool:
            raise ValueError("Expected 337 hours, int64 issue and boolean active mask")
        # PyTorch mutation counters catch load_state_dict and in-place updates.
        # Construct and place the module outside inference_mode for these checks.
        version = tuple(
            (id(v), v._version) for v in self.state_dict(keep_vars=True).values()
        )
        if reuse:
            if self._previous is None or version != self._version_at_issue:
                raise ValueError("No prior issue with these weights")
            current = x[..., :-1], g, q, active, issue
            checks = []
            for i, (now, old) in enumerate(zip(current, self._previous)):
                if now.shape != old.shape or now.dtype != old.dtype or now.device != old.device:
                    raise ValueError("Changed batch, dtype or device")
                same = now == old
                if i == 0:
                    same = same | (now.isnan() & old.isnan())
                checks.append(same.all())
            if not t.stack(checks).all():
                raise ValueError("Expected consecutive issues, unchanged history and layout")

        self._previous = None
        self._reuse = reuse
        out = super().forward(x, g, q, active, issue)
        self._previous = x[..., 1:].clone(), g.clone(), q.clone(), active.clone(), issue + 1
        self._version_at_issue = version
        return out
