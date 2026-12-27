"""An additive logit term on the learned read only. No change to the legacy sources."""
import hashlib
import sys
from pathlib import Path
from types import ModuleType

import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261225_field_learning"))
from portable import collect


def export():
    # As in inductive.py, use the tracked, device-independent source export.
    src = collect()
    anchor = b"        agg, level, trend, support = read("
    if src.count(anchor) != 1:
        raise RuntimeError("Check the shared read against the archived implementation")
    hook = b"        logits = self.adjust(logits, q, xy, valid, edge, stale, lifted)\n"
    return src.replace(anchor, hook + anchor)


source = export()
core_sha256 = hashlib.sha256(source).hexdigest()
core = ModuleType("refined_field")
exec(compile(source, "<refined_field>", "exec"), core.__dict__)
ARMS = ("bearing", "fixed_bearing", "range_control")


def alignment(xy, weight):
    """[B,Q,K,2], [B,Q,H,K] -> [B,Q,H,K]. O(K) per head, no self term."""
    unit = t.nn.functional.normalize(xy, dim=-1, eps=1e-6)
    # Explicit reductions keep the leave-self subtraction in FP32 under TF32.
    vectors = unit.unsqueeze(-3) * weight.unsqueeze(-1)
    other = vectors.sum(-2, keepdim=True) - vectors
    return (other * unit.unsqueeze(-3)).sum(-1)


class Direction(core.Experiment):
    def __init__(self, tag):
        super().__init__("111")
        if tag not in ARMS:
            raise ValueError(tag)
        self.tag = tag
        if tag != "fixed_bearing":
            self.coefficients = t.nn.Parameter(t.zeros(8, 12))

    def adjust(self, logits, q, xy, valid, edge, stale, lifted):
        radius = self.radii[:, None]
        distance = xy.norm(dim=-1)
        ratio = distance[..., None, :] / radius
        prior = -1.7 * t.log1p(ratio.square()) - 0.8 * stale[..., None, :]
        weight = core.normalize(prior, valid[..., None, :])
        if self.tag == "range_control":
            feature = ratio / (1 + ratio)
        else:
            feature = alignment(xy, weight)
        if self.tag == "fixed_bearing":
            return logits - 0.5 * feature[:, :, None]
        near = distance.masked_fill(~valid, 1e6).amin(-1, keepdim=True)
        static = t.cat([t.ones_like(near), q[..., 2:], near / (near + 100)], -1)
        by_head = t.stack([
            weight.square().sum(-1),
            (weight * edge[..., 2].abs().unsqueeze(-2)).sum(-1),
            (weight * stale.unsqueeze(-2)).sum(-1),
        ], -1)
        c = self.coefficients
        strength = static @ c[:, :8].T + (by_head * c[:, 8:11]).sum(-1)
        strength = strength[:, :, None] + (self.leads[:, None] / 6) * c[:, 11]
        return logits - strength.tanh().unsqueeze(-1) * feature[:, :, None]
