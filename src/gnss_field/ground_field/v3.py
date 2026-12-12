"""Anchor-free station graph. Hourly inputs end at the forecast origin."""

from dataclasses import dataclass, replace
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import FieldDataset
from .model import FieldPrediction, ForecastRequest


WINDOWS = (6, 24, 168, 720)


@dataclass
class StationHistory:
    values: torch.Tensor  # [B,S,L,1 or 3], mm, K, hPa. NaN means unavailable.
    geometry: torch.Tensor  # [B,S,8], xy in Mm, height in 3 km
    station_mask: torch.Tensor
    issue: torch.Tensor  # UTC epoch hours [B]


class GraphDataset(FieldDataset):
    """Fit-only context, disjoint supervision. Caller provides frozen fit statistics."""

    def __init__(self, path, fit, mean, std, device="cpu", *, calibration=(), paired_layout=False):
        super().__init__(path, device)
        if "dev_groups" not in self.geometry and "dev_ids" in self.geometry:
            import csv

            with (self.path / "split.csv").open(encoding="utf-8-sig") as f:
                groups = {
                    r["station"]: int(r["physical_group"])
                    for r in csv.DictReader(f)
                    if r["role"] == "dev"
                }
            self.geometry["dev_groups"] = np.asarray([groups[i] for i in self.geometry["dev_ids"]])
        self.paired_layout = paired_layout
        self.fit = np.asarray(fit, dtype=int)
        self.calibration = np.asarray(calibration, dtype=int)
        groups = self.geometry["train_groups"]
        for ids in (self.fit, self.calibration):
            if (ids < 0).any() or (ids >= len(groups)).any():
                raise ValueError("Invalid station roster")
        if np.intersect1d(groups[self.fit], groups[self.calibration]).size:
            raise ValueError("Calibration overlaps fit")
        self.mean = np.asarray(mean, dtype="f4")
        self.std = np.asarray(std, dtype="f4")
        if self.mean.shape not in ((1,), (3,)) or self.std.shape != self.mean.shape:
            raise ValueError("Expected ZWD or ZWD/T/P statistics")
        if not np.isfinite(self.mean).all() or not np.all(np.isfinite(self.std) & (self.std > 0)):
            raise ValueError("Invalid fit statistics")

    def batch(self, issue, context, query, role="train", history=720, leads=tuple(range(7))):
        context, query = np.asarray(context), np.asarray(query)
        if role == "calibration":
            if not np.isin(query, self.calibration).all():
                raise PermissionError("Invalid calibration query")
            role = "train"
        elif role == "train" and not np.isin(query, self.fit).all():
            raise PermissionError("Non-fit query")
        if role not in ("train", "dev") or history not in WINDOWS:
            raise ValueError("Unsupported split or history")
        if not np.isin(context, self.fit).all():
            raise PermissionError("Non-fit station")
        if not len(context) or not len(query) or not len(leads) or not np.isin(leads, range(7)).all():
            raise ValueError("Need stations, queries and integer leads 0..6")
        if (query < 0).any() or (query >= len(self.geometry[role])).any():
            raise IndexError("Invalid query")
        groups = self.geometry["train_groups"][context]
        if (
            len(np.unique(context)) != len(context)
            or (not self.paired_layout and len(np.unique(groups)) != len(groups))
            or np.intersect1d(groups, self.geometry[role + "_groups"][query]).size
        ):
            raise ValueError("Duplicate or overlapping physical sites")
        cutoff = int(np.datetime64("2019-01-01", "h").astype(int))
        if (role == "train" and issue + max(leads) >= cutoff) or (role == "dev" and issue < cutoff):
            raise PermissionError("Outside split")
        pos = int(np.searchsorted(self.hours, issue))
        lo = max(0, pos - history + 1)
        if issue + max(leads) >= int(np.datetime64("2020-01-01", "h").astype(int)) or not np.array_equal(
            self.hours[lo : pos + max(leads) + 1], np.arange(issue - (pos - lo), issue + max(leads) + 1)
        ):
            raise PermissionError("Outside hourly coverage")

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        raw = self.arrays["train"][lo : pos + 1][:, context, : len(self.mean)].transpose(1, 0, 2)
        obs = StationHistory(
            tensor(raw[None]),
            tensor(self.geometry["train"][context][None]),
            tensor(np.isfinite(raw[..., 0]).any(1)[None]),
            tensor([issue]),
        )
        steps = np.asarray(leads, dtype=int)
        req = ForecastRequest(
            tensor(self.geometry[role][query][None]),
            tensor(steps.astype("f4")),
            tuple(self.geometry[role + "_ids"][query].tolist()),
            tensor(issue + steps[None]),
        )
        label = self.arrays[role][pos + steps[:, None], query[None, :], 0].T[None]
        mask = np.isfinite(label)
        return obs, req, tensor(np.where(mask, (label - self.mean[0]) / self.std[0], 0.0)), tensor(mask)


def mlp(i, hidden, out):
    return nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, out))


def masked_weights(logits, mask):
    # Empty neighborhoods return exact zeros and finite derivatives.
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(-1).masked_fill(~mask, 0.0)


def window_tokens(raw, issue, length, mean, std):
    """Crop before binning. No older value, mask or age enters a shorter window."""
    x = raw[:, :, -length:]
    if x.size(2) < length:
        x = F.pad(x, (0, 0, length - x.size(2), 0), value=float("nan"))
    valid = torch.isfinite(x)
    norm = (torch.where(valid, x, mean) - mean) / std
    idx = torch.arange(length, device=x.device)
    age = idx[:, None] - torch.where(valid, idx[:, None], -1).cummax(2).values
    parts = []
    for past, recent, step in ((720, 168, 24), (168, 24, 6), (24, 0, 1)):
        n = min(length, past) - recent
        if n <= 0:
            continue
        if n % step:
            raise ValueError("History must align with time bins")
        sl = slice(length - recent - n, length - recent)
        count = valid[:, :, sl].unfold(2, step, step).sum(-1)
        avg = norm[:, :, sl].unfold(2, step, step).sum(-1) / count.clamp_min(1)
        end = idx[sl][step - 1 :: step]
        lag = end - length + 1
        hour = issue[:, None] + lag
        day = (hour.remainder(24) - (step - 1) / 2) * (2 * math.pi / 24)
        year = (hour.remainder(8766) - (step - 1) / 2) * (2 * math.pi / 8766)
        clock = torch.stack(
            [
                day.sin(),
                day.cos(),
                year.sin(),
                year.cos(),
                (lag - step + 1).expand_as(hour) / 720,
                lag.expand_as(hour) / 720,
                torch.full_like(day, step / 24),
            ],
            -1,
        )
        values = torch.stack([avg, count / step, age[:, :, end].float().log1p() / math.log(721)], -1)
        parts.append(torch.cat([values.flatten(-2), clock[:, None].expand(-1, x.size(1), -1, -1)], -1))
    return torch.cat(parts, 2), valid[..., 0].any(2)


class TimeEncoder(nn.Module):
    def __init__(self, width, meteo):
        super().__init__()
        self.zwd = nn.Linear(10, width)
        self.weather = mlp(6, 32, width) if meteo else None
        if meteo:
            nn.init.zeros_(self.weather[-1].weight)
            nn.init.zeros_(self.weather[-1].bias)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    2 * width,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.select = mlp(width * 2 + 2, 32, 1)

    def forward(self, obs, geo, lead, mean, std, windows, adaptive):
        states, masks, quality = [], [], []
        for length in windows:
            tok, active = window_tokens(obs.values, obs.issue, length, mean, std)
            x = self.zwd(torch.cat([tok[..., :3], tok[..., -7:]], -1)) + geo[:, :, None]
            if self.weather is not None:
                x = x + self.weather(tok[..., 3:9])
            b, s, t, w = x.shape
            causal = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
            x = x.reshape(b * s, t, w)
            for layer in self.layers:
                x = layer(x, src_mask=causal)
            states.append(self.norm(x[:, -1]).reshape(b, s, w))
            masks.append(active & obs.station_mask)
            quality.append(torch.stack([tok[..., 1].mean(2), tok[:, :, -1, 2]], -1))
        active = torch.stack(masks, -1)
        x = torch.stack(states, 2)
        a, l = torch.broadcast_tensors(x[:, None], lead[None, :, None, None])
        stats = torch.stack(quality, 2)[:, None].expand(*a.shape[:-1], 2)
        scores = self.select(torch.cat([a, l, stats], -1)).squeeze(-1)
        weights = masked_weights(scores if adaptive else torch.zeros_like(scores), active[:, None])
        return (weights[..., None] * a).sum(-2), active.any(-1), weights


def neighborhood(target, source, active, exclude_self=False):
    delta = target[:, :, None, :3] - source[:, None, :, :3]
    km = torch.linalg.vector_norm(delta[..., :2], dim=-1) * 1000
    allowed = active[:, None].expand_as(km)
    if exclude_self:
        allowed = allowed & ~torch.eye(km.size(1), device=km.device, dtype=torch.bool)
    distance = km.masked_fill(~allowed, torch.inf)
    ordered = distance.sort(-1).values
    # Include all ties at the boundary so station permutation cannot change the result.
    masks = [(distance <= ordered[..., min(k, km.size(-1)) - 1, None]) & allowed for k in (8, 32, 96)]
    edges = torch.cat([delta[..., :2] * 10, delta[..., 2:] * 3, torch.log1p(km[..., None] / 50)], -1)
    return edges, masks


class SpatialRead(nn.Module):
    """Four heads, shared key/value maps across three nested geographic radii."""

    def __init__(self, w):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(w, w, bias=False) for _ in range(3))
        self.bias = mlp(4, 32, 4)
        self.out = nn.Linear(w, w, bias=False)
        self.gates = mlp(3 * w + 2, 32, 2)

    def forward(self, query, nodes, hood, mode):
        edges, masks = hood

        def heads(x):
            return x.unflatten(-1, (4, -1)).transpose(2, 3)

        q, k, v = heads(self.q(query)), heads(self.k(nodes)), heads(self.v(nodes))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        scores = scores + self.bias(edges).movedim(-1, 1)[:, None]

        def read(mask):
            p = masked_weights(scores, mask[:, None, None])
            return self.out((p @ v).transpose(2, 3).flatten(-2))

        if mode in ("8", "32", "96"):
            return read(masks[("8", "32", "96").index(mode)]), None
        fine, mid, broad = [read(m) for m in masks]
        if mode == "equal":
            return (fine + mid + broad) / 3, None
        density = torch.stack(
            [
                masks[-1].float().sum(-1) / 96,
                (edges[..., 3] * masks[0]).sum(-1) / masks[0].sum(-1).clamp_min(1),
            ],
            -1,
        )
        density = density[:, None].expand(*query.shape[:-1], 2)
        g = self.gates(torch.cat([query, mid - broad, fine - mid, density], -1)).sigmoid()
        g32, g8 = g.split(1, -1)
        g8 = g32 * g8
        return broad + g32 * (mid - broad) + g8 * (fine - mid), torch.cat([g32, g8], -1)


class GraphLayer(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.local = SpatialRead(w)
        self.region = mlp(2 * w, w, w)
        self.norm = nn.LayerNorm(w)
        self.ff = nn.Sequential(nn.LayerNorm(w), mlp(w, 2 * w, w))

    def forward(self, x, active, hood, graph, mode):
        valid = active[:, None, :, None]
        h = self.norm(x) * valid
        if graph in ("local", "both"):
            x = x + self.local(h, h, hood, mode)[0]
        if graph in ("uniform", "both"):
            n = valid.sum(2, keepdim=True) - valid.long()
            others = (h.sum(2, keepdim=True) - h) / n.clamp_min(1)
            x = x + self.region(torch.cat([others, h - others], -1)) * (n > 0)
        return (x + self.ff(x)) * valid


class HeightCorrection(nn.Module):
    def __init__(self, w, channels):
        super().__init__()
        self.scale = mlp(w + channels, 64, 1)
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.constant_(self.scale[-1].bias, -math.log(2))
        self.edge = mlp(6, 64, 65)
        self.output = mlp(64 + w, 64, 1)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, obs, query, geo, qgeo, mean, std, mode):
        now = obs.values[:, :, -1]
        active = obs.station_mask & torch.isfinite(now[..., 0])
        level = torch.where(active, now[..., 0], 0.0)
        norm = (torch.where(torch.isfinite(now), now, mean) - mean) / std
        scale = 1 + 3 * self.scale(torch.cat([geo, norm], -1)).squeeze(-1).sigmoid()
        if mode != "dynamic":
            scale = torch.full_like(scale, 2.0)
        edges, masks = neighborhood(query, obs.geometry, active)
        shift = level[:, None] * torch.expm1(
            (-edges[..., 2].float() / scale[:, None].float()).clamp(-2, 2)
        )
        if mode == "free":
            shift = torch.zeros_like(shift)
        values = norm[:, None, :, 0].expand_as(shift)
        msg = self.edge(torch.cat([edges, values[..., None], (shift / std[0])[..., None]], -1))
        alpha = masked_weights(msg[..., 0], masks[1])
        hidden = (alpha[..., None] * msg[..., 1:]).sum(2)
        result = self.output(torch.cat([hidden, qgeo], -1)) * active.any(1)[:, None, None]
        return result, scale


class StationGraphField(nn.Module):
    def __init__(
        self,
        mean,
        std,
        width=128,
        rank=64,
        windows=WINDOWS,
        adaptive_time=True,
        graph="both",
        spatial="adaptive",
        physics="off",
    ):
        super().__init__()
        if graph not in ("direct", "local", "uniform", "both") or spatial not in (
            "8",
            "32",
            "96",
            "equal",
            "adaptive",
        ):
            raise ValueError("Unknown graph or spatial mode")
        if physics not in ("off", "free", "fixed", "dynamic"):
            raise ValueError("Unknown correction")
        if not windows or not set(windows) <= set(WINDOWS) or width % 4 or rank < 1:
            raise ValueError("Invalid model dimensions")
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        if (
            self.mean.shape not in ((1,), (3,))
            or self.mean.shape != self.std.shape
            or not (
                torch.isfinite(self.mean).all()
                and torch.isfinite(self.std).all()
                and (self.std > 0).all()
            )
        ):
            raise ValueError("Invalid normalization")
        self.windows, self.adaptive_time = tuple(windows), adaptive_time
        self.graph, self.spatial, self.physics = graph, spatial, physics
        self.geo = mlp(8, width, width)
        self.lead = nn.Embedding(7, width)
        self.clock = nn.Linear(4, width, bias=False)
        self.time = TimeEncoder(width, len(mean) == 3)
        self.layers = nn.ModuleList([GraphLayer(width) for _ in range(2)])
        self.read = SpatialRead(width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU())
        self.mu = nn.Linear(2 * width, 1)
        self.correction = HeightCorrection(width, len(mean))
        self.scale = nn.Linear(2 * width, 1)
        self.factor = nn.Linear(2 * width, rank)
        self.set_stage("mean")

    def set_stage(self, stage):
        if stage not in ("mean", "physics", "scale", "factor") or (
            stage == "physics" and self.physics == "off"
        ):
            raise ValueError("Invalid stage")
        self.requires_grad_(stage == "mean")
        for name, module in [
            ("physics", self.correction),
            ("scale", self.scale),
            ("factor", self.factor),
        ]:
            module.requires_grad_(stage == name)
        if stage == "physics" and self.physics != "dynamic":
            self.correction.scale.requires_grad_(False)
        if stage == "mean":
            self.time.select.requires_grad_(self.adaptive_time and len(self.windows) > 1)
            self.read.gates.requires_grad_(self.spatial == "adaptive")
            for layer in self.layers:
                local = self.graph in ("local", "both")
                layer.local.requires_grad_(local)
                layer.local.gates.requires_grad_(local and self.spatial == "adaptive")
                layer.region.requires_grad_(self.graph in ("uniform", "both"))
                layer.norm.requires_grad_(self.graph != "direct")
        return self

    def forward(self, obs, req, diagnostics=False):
        b, s, t, c = obs.values.shape
        if not s or not t or t > 720 or c != len(self.mean) or obs.geometry.shape != (b, s, 8):
            raise ValueError("Invalid station history")
        if (
            obs.station_mask.shape != (b, s)
            or obs.issue.shape != (b,)
            or req.geometry.shape != (b, len(req.keys), 8)
        ):
            raise ValueError("Invalid geometry or masks")
        steps = req.leads.tolist()
        if not steps or not req.keys or any(h not in range(7) for h in steps):
            raise ValueError("Expected h0 through F6")
        keys, pairs, inv = {}, {}, []
        for i, key in enumerate(req.keys):
            if key in keys and not torch.equal(req.geometry[:, i], req.geometry[:, keys[key]]):
                raise ValueError("Inconsistent duplicate geometry")
            keys[key] = i
            inv.extend(pairs.setdefault((key, h), len(pairs)) for h in steps)
        if (
            not torch.isfinite(req.geometry).all()
            or not torch.isfinite(obs.geometry[obs.station_mask]).all()
        ):
            raise ValueError("Nonfinite active geometry")
        obs = replace(obs, geometry=torch.where(obs.station_mask[..., None], obs.geometry, 0.0))
        lead = self.lead(req.leads.long())
        geo, qgeo = self.geo(obs.geometry), self.geo(req.geometry)
        x, active, weights = self.time(
            obs, geo, lead, self.mean, self.std, self.windows, self.adaptive_time
        )
        hood = (
            neighborhood(obs.geometry, obs.geometry, active, True)
            if self.graph in ("local", "both")
            else None
        )
        for layer in self.layers:
            x = layer(x, active, hood, self.graph, self.spatial)
        hours = obs.issue[:, None] + req.leads.long()[None]
        if req.target_hours is not None and not torch.equal(hours, req.target_hours):
            raise ValueError("Inconsistent target clock")
        day = hours.remainder(24) * (2 * math.pi / 24)
        year = hours.remainder(8766) * (2 * math.pi / 8766)
        timing = self.clock(torch.stack([day.sin(), day.cos(), year.sin(), year.cos()], -1))
        query = qgeo[:, None] + lead[None, :, None] + timing[:, :, None]
        decoded, gates = self.read(
            query, x, neighborhood(req.geometry, obs.geometry, active), self.spatial
        )
        hidden = self.head(query + decoded).transpose(1, 2).flatten(1, 2)
        mu = self.mu(hidden).reshape(b, len(req.keys), len(steps))
        correction, heights = None, None
        if self.physics != "off":
            correction, heights = self.correction(
                obs, req.geometry, geo, qgeo, self.mean, self.std, self.physics
            )
            mu = mu + correction
        sigma = F.softplus(self.scale(hidden).squeeze(-1).float()) + 0.02
        u = self.factor(hidden).float()
        diag = sigma / (1 + u.square().sum(-1)).sqrt()
        prediction = FieldPrediction(
            mu,
            u * diag[..., None],
            diag,
            torch.tensor(inv, device=mu.device),
            active.sum(-1),
            "station-graph-v3",
            features=hidden,
        )
        if diagnostics:
            return prediction, dict(time=weights, space=gates, correction=correction, height_km=heights)
        return prediction
