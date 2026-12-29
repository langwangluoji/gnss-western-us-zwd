"""One additional control for asynchronous reports, with the original decoder."""

from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
import motion
from asynchronous import schedules
from world import HERE, OUT, MEAN, draw, layout, blocks, reports, sha

SOURCE = (
    "pair_read_design.json",
    "asynchronous_design.json",
    "asynchronous.py",
    "pair_read.py",
    "motion.py",
    "world.py",
    "architecture.json",
    "protocol.json",
)
DEST = HERE / "pair_read_results"
WORK = OUT / "pair_read"
ARMS = ("native", "rectangle", "pair_U", "pair_S")
LAYOUTS = ("open", "cluster")
MASKS = ("grouped2", "staggered2", "grouped3", "staggered3", "block", "spread")
WIDTHS = (1, 3, 6)


def pairs(raw, xy):
    """Use each lagged product whenever its own two endpoints are available."""
    available = raw.isfinite()
    y = raw.nan_to_num()
    mean = y.sum(-1, keepdim=True) / available.sum(-1, keepdim=True).clamp_min(1)
    z = torch.where(available, (y - mean) / 20, 0.0)
    diff = (xy.unsqueeze(-3) - xy.unsqueeze(-2)) / 90
    w = diff * torch.exp(-0.5 * diff.square().sum(-1, keepdim=True))
    valid = available.float()
    scores = []
    for d in WIDTHS:
        f = z[..., :-d] @ z[..., d:].transpose(-2, -1)
        n = valid[..., :-d] @ valid[..., d:].transpose(-2, -1)
        numerator = (w * (f - f.transpose(-2, -1)).unsqueeze(-1)).sum((-3, -2)) * 0.5
        denominator = (w.square() * n.unsqueeze(-1)).sum((-3, -2)) * 0.5
        scores.append(numerator / (1 + denominator.sqrt()))
    return torch.stack(scores, -1)


class PairRead(motion.MotionRead):
    def forward(self, *args):
        # Single serial forward. Keep the archived parent's tensors and code intact.
        with patch.object(motion, "evidence", pairs):
            return super().forward(*args)


def make(backbone, arm):
    if arm == "native":
        return motion.make(backbone, "native")
    if arm == "rectangle":
        return motion.make(backbone, "signed")
    mode = {"pair_S": "signed", "pair_U": "unsigned"}[arm]
    net = motion.make(backbone, mode)
    net.motion = PairRead(mode, 1)
    return net


def design(template, geo, mask):
    if mask in ("block", "spread"):
        return layout(template, geo, mask)
    return replace(
        layout(template, geo, "block"),
        mask=schedules(template, int(mask[-1]))[mask[:-1]],
    )


def cases(templates):
    for template in templates:
        for geo in LAYOUTS:
            for mask in MASKS:
                yield (template, geo, mask), design(template, geo, mask)


def training(seed, monitor=False):
    ids = range(880, 882) if monitor else range(800, 864)
    size = 128 if monitor else 32000
    n, r = divmod(size, len(ids) * len(LAYOUTS) * len(MASKS))
    for j, (_, g) in enumerate(cases(ids)):
        yield g, draw(g, [519221, seed, int(monitor), j], n + int(j < r))


def matrices(g):
    """A direct quadratic form on observed coordinates, independent of torch."""
    pos, _ = g.locations()
    dx = pos[None, :, :2] - pos[:, None, :2]
    dt = pos[None, :, 2] - pos[:, None, 2]
    weight = (dx[:, :, 0] / 90) * np.exp(-0.5 * ((dx / 90) ** 2).sum(2))
    station = np.where(g.mask)[0]
    same = station[:, None] == station[None, :]
    P = np.eye(len(pos)) - same / same.sum(1, keepdims=True)
    basis = []
    for lag in WIDTHS:
        B = np.where(dt == lag, weight, 0.0)
        norm = 1 + np.sqrt(0.5 * np.sum(B * B))
        basis.append(P @ (0.5 * (B + B.T)) @ P / (norm * 20**2))
    return np.stack(basis)


def moments(g, values):
    """Check offset and sign contrast; true covariance used only for this audit."""
    basis = matrices(g)
    means = []
    for sign in (1, -1):
        c = blocks(g, sign * np.array([18.0, 0.0]))[0]
        means.append(np.einsum("dij,ij->d", basis, c))
    y = reports(g, values.obs)
    direct = np.einsum("bi,dij,bj->bd", y, basis, y, optimize=True)
    scores = []
    for d, i in enumerate(WIDTHS):
        q = direct[:, d]
        scores.append(
            dict(
                lag=i,
                offset=(means[0][d] + means[1][d]) * 0.5,
                separation=(means[0][d] - means[1][d]) * 0.5,
                observed_offset=q.mean(),
                observed_separation=(q * values.sign).mean(),
            )
        )
    return direct, scores


def sources(*additional):
    return {k: sha(HERE / k) for k in (*SOURCE, *additional)}


def terminal_gate(x, w):
    return np.tanh(x @ w)


def excess(gate, a, b, target):
    return np.mean(((a + b) * 0.5 + gate[:, None] * (a - b) * 0.5 - target) ** 2)


def truth(sample):
    return sample.target[:, :, 0] - MEAN
