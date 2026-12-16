"""Causal neighbor messages and an independent local transport estimate."""

import torch as t
from torch import nn


def links(dst, src, k, self_edge=False):
    offset = src[None, :, :3] - dst[:, None, :3]
    km = offset[..., :2].norm(dim=-1) * 1000
    if self_edge:
        km.fill_diagonal_(float("inf"))
    dist, ix = km.topk(k, largest=False)
    r = offset[t.arange(len(dst), device=dst.device)[:, None], ix]
    unit = r[..., :2] * 1000 / dist[..., None].clamp_min(1)
    return ix, t.cat([unit, r[..., 2:3] * 3, (dist / 100).unsqueeze(-1)], -1)


def solve2(g, b, ridge):
    a, c = g.unbind(-1)
    aa = (a * a).sum(-1) + ridge
    cc = (c * c).sum(-1) + ridge
    ac = (a * c).sum(-1)
    det = (aa * cc - ac.square()).clamp_min(1e-10)
    at = (a * b).sum(-1)
    ct = (c * b).sum(-1)
    return t.stack([(cc * at - ac * ct) / det, (aa * ct - ac * at) / det], -1)


def transport(z, edge):
    # z [..., K, 8], 8 consecutive hours ending at issue. Project to query elevation.
    w = (-edge[..., 3]).exp() * z.isfinite().all(-1)
    value = z.nan_to_num() * t.exp((edge[..., 2] / 2).clamp(-1, 1))[..., None]
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
    loc = edge[..., :2] * edge[..., 3:] * 100
    center = (w[..., None] * loc).sum(-2, keepdim=True)
    dz = value.transpose(-2, -1)
    mean = (dz * w[..., None, :]).sum(-1)
    grad = solve2(
        (loc - center).unsqueeze(-3) * w.sqrt()[..., None, :, None],
        (dz - mean[..., None]) * w.sqrt()[..., None, :],
        100.0,
    )
    velocity = solve2(grad[..., :-1, :], -mean.diff(dim=-1), 0.01)
    velocity = velocity / (velocity.norm(dim=-1, keepdim=True) / 80).clamp_min(1)
    rate = -(grad[..., -1, :] * velocity).sum(-1)
    return t.stack([rate.clamp(-5, 5), (w.gt(0).sum(-1) >= 5).float()], -1)


def preprocess(x, g, q):
    si, se = links(g, g, 12, True)
    qi, qe = links(q, g, 16)
    adv = t.cat([transport(v[:, qi], qe) for v in x.split(12)])
    ok = x.isfinite()
    pair = ok[:, :, 1:] & ok[:, :, :-1]
    value = ((x[:, :, 1:] - 80) / 50).nan_to_num()
    diff = (x.diff(dim=2) / 10).nan_to_num()
    raw = t.stack([value, diff, ok[:, :, 1:].float(), pair.float()], -1)
    return raw, si, se, qi, qe, adv


def norm_weights(score, ok):
    a = score.masked_fill(~ok, -1e4).softmax(-1) * ok
    return a / a.sum(-1, keepdim=True).clamp_min(1e-8)


class GraphMemory(nn.Module):
    def __init__(self, mode, width=32):
        super().__init__()
        self.mode = mode
        self.edge = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        self.late = nn.Linear(7 * 6, 16)
        self.cell = (nn.GRU if mode.startswith("gru") else nn.LSTM)(
            10, width, batch_first=True
        )
        self.read = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        self.out = nn.Sequential(
            nn.Linear(width + 16 + 7 + 3, 48), nn.SiLU(), nn.Linear(48, 7)
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def messages(self, x, si, se):
        # Every frame sees its own and adjacent station observations through that hour.
        b, s, steps, _ = x.shape
        other = x[t.arange(b, device=x.device)[:, None, None], si].transpose(2, 3)
        me = x[:, :, :, None, :]
        edge = se[:, :, None].expand(-1, -1, steps, -1, -1)
        inp = t.cat(
            [
                edge,
                (other[..., :2] - me[..., :2]).abs(),
                other[..., 1:2],
                other[..., 3:],
            ],
            -1,
        )
        a = norm_weights(
            self.edge(inp).squeeze(-1) - edge[..., 3], other[..., 2].bool()
        )
        avg = (a[..., None] * other).sum(-2)
        direction = (a[..., None] * other[..., 1:2] * edge[..., :2]).sum(-2)
        return t.cat([avg, direction], -1)

    def forward(self, x, si, se, qi, qe, p, intervene=None):
        b, s, steps, _ = x.shape
        m = self.messages(x, si, se)
        if intervene == "reverse":
            m = m.flip(2)
        if intervene == "no_direction":
            m = t.cat([m[..., :4], -m[..., 4:]], -1)
        if self.mode == "local":
            m = t.zeros_like(m)
        late = self.mode.endswith("late")
        cellin = t.cat([x, t.zeros_like(m) if late else m], -1)
        hidden = self.cell(cellin.flatten(0, 1))[0][:, -1].reshape(b, s, -1)
        # Same ordered late readout in both arms; isolate the additional recurrent path.
        side = self.late(m.flatten(2))
        feat = t.cat([hidden, side], -1)
        batch = t.arange(b, device=x.device)[:, None, None]
        last = x[batch, qi, -1]
        score = self.read(t.cat([qe, last[..., 1:3]], -1)).squeeze(-1) - qe[..., 3]
        valid = x[..., 2].bool().any(-1)[batch, qi]
        weights = norm_weights(score, valid)
        decoded = (weights[..., None] * feat[batch, qi]).sum(2)
        local = (weights[..., None] * last[..., :3]).sum(2)
        residual = self.out(t.cat([decoded, (p - 80) / 50, local], -1)) * 5
        return p + residual


def loss(pred, y, adv, mode):
    valid = t.isfinite(y)
    err = (pred - y.nan_to_num()) * valid
    obj = err.square().sum() / valid.sum().clamp_min(1)
    if mode in ("adv", "reverse", "smooth"):
        rate, ok = adv.unbind(-1)
        slope = {"adv": 1, "reverse": -1, "smooth": 0}[mode] * rate
        residual = pred.diff(dim=-1) - slope[..., None]
        obj = obj + 0.5 * (residual.square() * ok[..., None]).mean()
    return obj
