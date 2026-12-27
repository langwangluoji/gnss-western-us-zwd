"""End-to-end same-hour contrasts, paired with a level-only input."""
import torch as t
from direction import core

ARMS = ("local_delta", "local_plain")


def local_terms(distance, valid, lifted, dh, relief, contrast):
    logw = -1.7 * t.log1p((distance / 25).square())
    wide = -1.7 * t.log1p((distance / 140).square())
    u = core.normalize(logw, valid)
    v = core.normalize(wide, valid)
    tv = 0.5 * (u - v).abs().sum(-1)
    # Both kernels operate on exactly the same set and height datum.
    if contrast:
        # Center at a common reading for exact zero on constant inputs.
        centre = (lifted * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
        value = ((u - v) * (lifted - centre)).sum(-1)
    else:
        value = (0.5 * (u + v) * lifted).sum(-1)
    nearest = distance.masked_fill(~valid, 1e6).amin(-1)
    features = t.stack([t.ones_like(tv), tv, u.square().sum(-1), nearest / (nearest + 100),
                        (u * dh.abs()).sum(-1), relief, valid.float().mean(-1)], -1)
    return value * tv, features


class LocalRead(core.Experiment):
    def __init__(self, tag):
        super().__init__("111")
        if tag not in ARMS:
            raise ValueError(tag)
        self.tag = tag
        self.gate_local = t.nn.Parameter(t.zeros(8))

    def adjust(self, logits, q, xy, valid, edge, stale, lifted):
        self.local = local_terms(xy.norm(dim=-1), valid & (stale == 0), lifted,
                                 edge[..., 2], q[..., 5], self.tag == "local_delta")
        return logits

    def predict(self, *args):
        pred, level, params = super().predict(*args)
        value, feat = self.local
        strength = (feat * self.gate_local[:7]).sum(-1, keepdim=True)
        gate = (strength + self.leads / 6 * self.gate_local[7]).tanh()
        return pred + value.unsqueeze(-1) * gate, level, params


if __name__ == "__main__":
    import argparse
    from fit import run
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-only", action="store_true")
    run("B", ["fit.py", "direction.py", "design.json", "local_read.py",
              "local_plan.json", "test_local_read.py"], ARMS, LocalRead, parser.parse_args().pilot_only)
