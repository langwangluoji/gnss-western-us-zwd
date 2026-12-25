"""Local linear response of a softmax spatial read and its signed attribution."""

import numpy as np
import torch as t


PATHS = ("direct", "height", "query", "key", "shift", "decoder", "update")
AGGREGATES = ("weights", "read", "total")
METRICS = (
    "projection",
    "relative_norm",
    "absolute",
    "signed",
    "negative",
    "d50",
    "d90",
    "within100",
    "age0",
    "age0_6",
    "age168plus",
    "cosine",
)


def score_differential(w, lifted):
    """Coefficient of each score perturbation in the multi-head average."""
    assert w.ndim == lifted.ndim + 1
    assert w.shape[-1] == lifted.shape[-1]
    centred = lifted.unsqueeze(-2) - (w * lifted.unsqueeze(-2)).sum(-1, keepdim=True)
    return (w * centred / w.size(-2)).detach()


def decompose(y, input_value, parts):
    order = list(PATHS)
    assert list(parts) == order
    pieces = [
        t.autograd.grad(parts[k].sum(), input_value, retain_graph=True)[0]
        for k in order
    ]
    direct, height, query, key, shift, decoder, update = pieces
    weights = query + key + shift
    read = direct + height + weights
    total = t.autograd.grad(y.sum(), input_value, retain_graph=True)[0]
    mismatch = (total - (read + decoder + update)).abs().amax().item()
    return t.stack([*pieces, weights, read, total], dim=1), mismatch


def response(jacobian, km):
    """Each row is one query. Each raw measurement is one input coordinate."""
    assert jacobian.ndim == 4
    assert jacobian.shape[1] == len(PATHS) + len(AGGREGATES)
    assert jacobian.size(-1) >= 169
    assert km.shape == (len(jacobian), jacobian.shape[2])
    jacobian = jacobian.double()
    full = jacobian[:, -1:]
    norm2 = full.square().sum((2, 3))
    assert norm2.min() > 1e-10
    dot = (jacobian * full).sum((2, 3))
    inner = dot / norm2
    norm = (jacobian.square().sum((2, 3)) / norm2).sqrt()
    cosine = t.where(norm > 0, inner / norm, t.zeros_like(norm))
    val = jacobian.abs()
    l1 = val.sum((2, 3))
    mass = val / l1.clamp_min(1e-30)[..., None, None]
    d, ix = km.double().sort(1)
    spatial = mass.sum(-1).gather(-1, ix[:, None].expand(-1, mass.size(1), -1))

    def radius(level):
        j = (spatial.cumsum(-1) < level).sum(-1).clamp_max(d.shape[1] - 1)
        return t.where(l1 > 0, d.gather(1, j), t.full_like(l1, t.nan))

    data = t.stack(
        [
            inner,
            norm,
            l1,
            jacobian.sum((2, 3)),
            (mass * (jacobian < 0)).sum((2, 3)),
            radius(0.5),
            radius(0.9),
            (mass.sum(-1) * (km[:, None] <= 100)).sum(-1),
            mass[..., -1].sum(-1),
            mass[..., -7:].sum((2, 3)),
            mass[..., :-168].sum((2, 3)),
            cosine,
        ],
        dim=-1,
    )
    assert data.shape[-1] == len(METRICS)
    return data.detach().numpy()


def check_summary(raw):
    assert raw.shape[-2:] == (len(PATHS + AGGREGATES), len(METRICS))
    projection = raw[..., 0]
    assert np.isfinite(projection).all()
    assert np.isfinite(
        raw[..., [i for i in range(len(METRICS)) if i not in (5, 6)]]
    ).all()
    gap = projection[..., : len(PATHS)].sum(-1) - 1.0
    np.testing.assert_allclose(gap, 0, atol=1e-4)
    np.testing.assert_allclose(projection[..., -1], 1, atol=1e-12)
    np.testing.assert_allclose(
        projection[..., -3], projection[..., 2:5].sum(-1), atol=1e-5
    )
    np.testing.assert_allclose(
        projection[..., -2], projection[..., :5].sum(-1), atol=1e-5
    )
    assert np.nanmax(np.abs(raw[..., -1])) <= 1 + 1e-10
    assert np.array_equal(np.isnan(raw[..., 5]), raw[..., 2] == 0)
    assert np.array_equal(np.isnan(raw[..., 6]), raw[..., 2] == 0)
    return float(np.max(np.abs(gap)))
