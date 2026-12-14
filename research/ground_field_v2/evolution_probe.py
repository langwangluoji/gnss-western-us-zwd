"""Frozen Space residual pilot. Inputs use conditioning stations through issue only."""

import sys
import torch
from torch import nn
import numpy as np
import pandas as pd
from v31_calibration import (
    cache,
    data,
    primary,
    layouts,
    cal,
    tc,
    td,
    cg,
    dg,
    geo,
    hours,
    cut,
    split,
    seeds,
    base,
)

out = base.parents[1] / "experiments/us/20261214_evolution"
device = "cuda"


def transport(z, xy, anomaly=False):
    # z: samples x hours x neighbors. Local planes of raw ZWD or temporal anomalies.
    w = torch.exp(-xy.norm(dim=-1) / 75) * torch.isfinite(z).all(1)
    z = z.nan_to_num()

    def center(a):
        return a - (a * w[:, None]).sum(-1, keepdim=True) / w.sum(-1)[
            :, None, None
        ].clamp_min(1e-8)

    p = center(xy.transpose(1, 2))
    a = center(z - z.mean(1, keepdim=True) if anomaly else z)

    def solve(g, b, ridge):
        return torch.linalg.solve(
            g.transpose(1, 2) @ g + ridge * torch.eye(2, device=z.device),
            g.transpose(1, 2) @ b,
        )

    sw = w.sqrt().unsqueeze(-1)
    grad = solve(p.transpose(1, 2) * sw, a.transpose(1, 2) * sw, 100.0).transpose(1, 2)
    mean = (z * w[:, None]).sum(-1) / w.sum(-1, keepdim=True).clamp_min(1e-8)
    vel = solve(grad[:, :-1], -mean.diff()[:, :, None], 0.01).squeeze(-1)
    vel = vel / (vel.norm(dim=-1, keepdim=True) / 80).clamp_min(1)
    rate = -(grad * vel[:, None]).sum(-1).clamp(-5, 5)
    valid = (w.gt(0).sum(1) >= 5) & (w.sum(1) > 0.1)
    rate = rate * valid[:, None]
    return torch.stack(
        [
            (mean - 80) / 50,
            (mean - mean[:, -1:]) / 10,
            grad[:, :, 0] * 10,
            grad[:, :, 1] * 10,
            torch.ones_like(mean) * valid[:, None],
            rate / 3,
        ],
        -1,
    )


def build(dev):
    t, g = (td, dg) if dev else (tc, cg)
    assert t.min() >= hours[0] + 12 and t.max() + 6 < (cut + 8760 if dev else cut)
    raw = np.load(data / "train.npy", mmap_mode="r")
    feats, truth = [], []
    for key in primary:
        c = np.array(layouts[key])
        assert set(c) <= set(split["fit"]) and not set(c) & set(cal)
        d = (geo["train"][c, :2][None] - g[:, None, :2]) * 1000
        k = np.argsort(np.linalg.norm(d, axis=2))[:, :16]
        xy = torch.tensor(d[np.arange(len(g))[:, None], k], device=device)
        x = torch.tensor(
            raw[(t - hours[0])[:, None, None] + np.arange(-12, 1)[None, :, None], c, 0],
            device=device,
        )
        batches = []
        for part in x.split(12):
            z = part[:, :, k].transpose(1, 2).reshape(-1, 13, 16)
            batches.append(
                transport(z, xy.repeat(len(part), 1, 1), "--anomaly" in sys.argv)
            )
        feats.append(torch.cat(batches))
        # Only calibration targets enter physics loss. Never pass future values to the encoder.
        if not dev:
            truth.append(
                raw[(t - hours[0])[:, None, None] + np.arange(7), cal[:, None], 0]
            )
    return torch.cat(feats), (
        None if dev else torch.tensor(np.stack(truth), device=device).reshape(-1, 7)
    )


def errors(dev, seed):
    role = "dev" if dev else "cal"
    return torch.tensor(
        np.stack(
            [
                np.load(cache / f"{role}_{seed}_{key}.npz")["errors"][0]
                for key in primary
            ]
        ),
        device=device,
    )


class Head(nn.Module):
    def __init__(self, kind, placement):
        super().__init__()
        self.kind, self.place = kind, placement
        self.emb = nn.Linear(5 + int(placement == "input"), 16)
        self.core = (
            nn.MultiheadAttention(16, 2, batch_first=True)
            if kind == "attention"
            else getattr(nn, kind)(16, 16, batch_first=True)
        )
        self.head = nn.Linear(16, 6)

    def forward(self, x):
        a = self.emb(x[:, :, : self.emb.in_features])
        if self.kind == "attention":
            a = a + torch.linspace(-1, 0, 13, device=x.device)[
                None, :, None
            ] * torch.linspace(-1, 1, 16, device=x.device)
            y = self.core(a[:, -1:], a, a, need_weights=False)[0]
        else:
            y = self.core(a)[0]
        r = self.head(y[:, -1]) * 3
        if self.place == "output":
            r = r + 0.2 * x[:, -1, -1:] * 3 * torch.arange(1, 7, device=x.device)
        return nn.functional.pad(r, (1, 0))


def run():
    torch.manual_seed(33)
    x, y = build(False)
    v, _ = build(True)
    print(x.shape, v.shape, x[:, -1, 4].mean(), v[:, -1, 4].mean(), flush=True)
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    rows = []
    for seed in seeds:
        e = errors(False, seed).reshape(-1, 7)
        ref = errors(True, seed)
        idx = torch.randint(
            len(x),
            (400, 256),
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        )

        def score(name, r):
            err = ref + r.reshape_as(ref)
            assert torch.equal(err[..., 0].nan_to_num(), ref[..., 0].nan_to_num())
            macro = err.square().nanmean(1).sqrt().nanmean(1)
            for i, row in enumerate(macro.tolist()):
                rows.append([seed, i, name, *row])
            print(seed, name, macro.mean(0).tolist(), flush=True)

        score("Space", torch.zeros_like(ref))
        for kind, place in [
            ("GRU", "none"),
            ("LSTM", "none"),
            ("attention", "none"),
            ("GRU", "input"),
            ("GRU", "loss"),
            ("GRU", "zero"),
            ("GRU", "output"),
        ]:
            torch.manual_seed(seed)
            m = Head(kind, place).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            for j in idx:
                r = m(x[j])
                u = e[j] + r
                loss = u[:, 1:].nan_to_num().square().mean()
                if place in ("loss", "zero"):
                    residual = (u + y[j]).diff() - (
                        3 * x[j, -1, -1:] if place == "loss" else 0
                    )
                    loss = (
                        loss
                        + 0.5 * (residual.nan_to_num().square() * x[j, -1, 4:5]).mean()
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                score(kind + "_" + place, torch.cat([m(b) for b in v.split(4096)]))
    df = pd.DataFrame(
        rows, columns=["seed", "layout", "model", *[f"h{i}" for i in range(7)]]
    )
    assert df.notna().all().all() and len(df) == 48
    df.to_csv(
        out / ("anomaly.csv" if "--anomaly" in sys.argv else "scores.csv"), index=False
    )
    print(df.groupby("model").mean().iloc[:, 2:].round(4).to_string())


if __name__ == "__main__":
    run()
