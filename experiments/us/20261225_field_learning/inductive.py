"""Portable wet-field model and geographically matched variants.

Build the original definition from tracked, named Python blocks. The sole
optional source change affects the column lift, not the edge representation.
"""

import importlib.util
import hashlib
from pathlib import Path

import torch as t
from portable import collect
from domain import WORK, immutable


def module(destination=None):
    file = Path(destination) if destination else WORK / "core/wet_field.py"
    original = collect()
    expr = b"edge[..., 2] / gather(s, idx).squeeze(-1)"
    assert original.count(expr) == 1
    scale = b"getattr(self, 'vertical_lift', 1.)"
    data = original.replace(expr, b"(" + expr + b") * " + scale)
    immutable(file, data)
    if hashlib.sha256(file.read_bytes()).digest() != hashlib.sha256(data).digest():
        raise RuntimeError("Source mismatch")
    spec = importlib.util.spec_from_file_location("wet_field", file)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


net = module()


def relative_inputs(layer, args):
    x = args[0]
    return (t.cat([0 * x[..., :2], x[..., 2:]], -1),)


def relative_gate(layer, args):
    x = args[0]
    return (t.cat([x[..., :32], x[..., 32:34] * 0, x[..., 34:]], -1),)


class Geographic(net.Model):
    """Keep projected offsets, distances and static terrain for every variant."""

    def __init__(self, tag):
        super().__init__("joint")
        sample, rule = tag.split("_")
        assert sample in ("full", "mixed", "south", "north")
        if rule == "relative":
            self.geo.register_forward_pre_hook(relative_inputs)
            self.long.gating.register_forward_pre_hook(relative_gate)
        elif rule == "raw":
            assert sample == "full"
            self.vertical_lift = 0.0
        elif rule != "absolute":
            raise ValueError(tag)
