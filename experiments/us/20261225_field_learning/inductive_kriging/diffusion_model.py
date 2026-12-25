"""Inductive, undirected, order-two graph reconstruction with a 24 h input."""

import torch as t
from torch import nn

LENGTH = 24
WIDTH = 64


def proximity(g, scale):
    """Locations use the same horizontal unit of 1000 km as the other models."""
    d = (g[..., :, None, :2] - g[..., None, :, :2]) * (1000.0 / scale)
    return (-d.square().sum(-1)).exp()


def transition(kernel, present):
    # Rows with no observations anywhere in their history are omitted as references.
    a = kernel * present[..., None, :] * present[..., :, None]
    return a / a.sum(-1, keepdim=True).clamp_min(1.0e-12)


def units(g, method):
    if method == "raw":
        return t.full_like(g[..., 2], 0.01)
    if method != "lift":
        raise ValueError(method)
    return ((3.0 / 2.2) * g[..., 2]).clamp(-1.0, 1.0).exp() * 0.01


class Convolution(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.linear = nn.Linear(3 * n_in, n_out)

    def forward(self, x, P):
        first = P @ x
        second = 2 * (P @ first) - x
        return self.linear(t.cat([x, first, second], -1))


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = Convolution(LENGTH, WIDTH)
        self.mid = Convolution(WIDTH, WIDTH)
        self.end = Convolution(WIDTH, LENGTH)

    def forward(self, x, P):
        u = t.relu(self.start(x, P))
        z = u + t.relu(self.mid(u, P))
        return self.end(z, P)


def estimator(net, ref, x, g, q, scale, method):
    """Returns normalized full reconstructions and a forecast at each query in mm."""
    assert x.shape[-1] == LENGTH
    points = t.cat([g, q], dim=1)
    source = ref & x.isfinite().any(-1)
    exists = t.cat([source, t.ones_like(q[..., 0], dtype=t.bool)], dim=1)
    unknown = x.new_zeros(len(x), q.size(1), LENGTH)
    z = t.cat([x.nan_to_num() * source[..., None], unknown], dim=1)
    a = units(points, method)
    P = transition(proximity(points, scale), exists)
    values = net(z * a[..., None], P)
    return values, values[:, g.size(1) :, -1] / a[:, g.size(1) :]


def training(net, sequence, mask, context_size, full_kernel, amplitude):
    """The full training signal occurs in the loss. Queries are hidden at all times."""
    in_use = mask & sequence.isfinite().any(-1)
    measured = in_use[..., :context_size]
    live = t.cat([measured, mask[..., context_size:]], -1)
    P = transition(full_kernel, live)
    target = sequence.nan_to_num() * amplitude[..., None]
    source = target[..., :context_size, :] * measured[..., None]
    missing = t.zeros_like(target[..., context_size:, :])
    prediction = net(t.cat([source, missing], dim=-2), P)
    valid = sequence.isfinite() & live[..., None]
    objective = ((prediction - target).square() * valid).sum() / valid.sum().clamp_min(
        1
    )
    return objective, prediction, valid
