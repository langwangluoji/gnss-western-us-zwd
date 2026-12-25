"""Additional single changes to the graph, with original weights and dimensions."""

import torch as t

from inductive import net

TAGS = ("delta_off", "local_off", "cap168", "cap336", "shared_gate")


def disable_carry(module, args, result):
    # Precisely zero gate in float32. The difference feature is removed separately.
    return t.cat([result[..., :1] * 0 - 1000, result[..., 1:]], -1)


def disable_local(module, args):
    x = args[0]
    return (t.cat([x[..., :2], x[..., 2:3] * 0, x[..., 3:]], -1),)


def shared(module, args):
    return (0 * args[0],)


def limit(module, args, result):
    # All gate logits remain finite. The original masked normalization
    # still rejects empty pools.
    choice = module.which
    override = result * 0 - 20000
    return override.index_fill(-1, choice, 0.0)


class Pathway(net.Model):
    def __init__(self, tag):
        super().__init__("joint")
        if tag == "delta_off":
            self.update.register_forward_pre_hook(net.reset_delta)
            self.update.register_forward_hook(disable_carry)
        elif tag == "local_off":
            self.update.register_forward_pre_hook(disable_local)
        elif tag in ("cap168", "cap336"):
            self.long.gating.register_buffer(
                "which", t.tensor([2 if tag == "cap168" else 3]), persistent=False
            )
            self.long.gating.register_forward_hook(limit)
        elif tag == "shared_gate":
            self.long.gating.register_forward_pre_hook(shared)
        else:
            raise ValueError(tag)
