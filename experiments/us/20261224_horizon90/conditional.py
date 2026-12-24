"""Conditional response coefficients for joint daily and aggregated verification."""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from bank import LAGS, NCHAN
from compare import DEV, FIT, assess, open_set, windows
from daily import LAYOUTS, OUT, dump, sha
from season import annual
from torch import nn

FEATURES = NCHAN * len(LAGS)
DEST = OUT / "learned"
NCONTEXT = 20


def interpolator():
    knots = [1, 2, 3, 4, 5, 7, 10, 15, 22, 30, 45, 60, 75, 90]
    h = np.arange(1, 91)
    return np.stack([np.interp(h, knots, v) for v in np.eye(len(knots))]).astype("f4")


def make_features(f):
    n = len(f["orig"])
    m = len(f["stations"])
    bank = f["bank"].reshape(n, m, -1)
    g = f["coords"].copy()
    g[:, 0] -= 0.9
    g[:, 3] -= 1.3
    g[:, 4] -= 0.8
    features = np.concatenate(
        [
            bank,
            f["aux"] - 0.5,
            np.broadcast_to(g[None], (n, m, g.shape[-1])),
            np.broadcast_to(annual(f["orig"], 2)[:, None, 1:], (n, m, 4)),
            (f["mu"][:n, :, None] - 80) / 50,
            (f["scale"][:n, :, None] - 30) / 15,
        ],
        axis=-1,
    )
    assert features.shape[2] == FEATURES + NCONTEXT and np.isfinite(features).all()
    return features.astype("f4")


def build():
    DEST.mkdir(exist_ok=True)
    counts = np.load(OUT / "ols.npz")["n"]
    path = DEST / "batch.npy"
    tmp = path.with_suffix(".tmp.npy")
    cache = np.lib.format.open_memmap(
        tmp, "w+", dtype="f4", shape=(int(counts.sum()), FEATURES + NCONTEXT + 90)
    )
    off = 0
    for yr in FIT:
        for key in LAYOUTS:
            f = open_set(yr, key)
            x = make_features(f)
            y = windows(f["labels"])
            m = np.isfinite(y).all(-1)
            target = (y[m] - windows(f["mu"])[m]) / windows(f["scale"])[m]
            cache[off : off + len(target)] = np.concatenate([x[m], target], axis=1)
            off += len(target)
    assert off == len(cache)
    cache.flush()
    del cache
    os.replace(tmp, path)
    print(path, off, flush=True)


class Conditional(nn.Module):
    """Regime-conditioned linear filter. A zero anomaly bank maps exactly to zero."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        basis = torch.from_numpy(interpolator())
        self.register_buffer("basis", basis)
        rank = 24
        self.delta = nn.Linear(FEATURES, len(basis), bias=False)
        self.conditioner = nn.Sequential(
            nn.Linear(NCONTEXT, 32), nn.SiLU(), nn.Linear(32, rank), nn.Tanh()
        )
        self.reduction = nn.Linear(FEATURES, rank, bias=False)
        self.head = nn.Linear(rank, len(basis), bias=False)
        self.storm = nn.Linear(10, rank, bias=False)
        self.register_buffer(
            "scale",
            torch.repeat_interleave(
                torch.tensor([1.0, 1.0, 1.1, 1.2, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5]), NCHAN
            ),
        )
        self.register_buffer("taper", torch.exp(-torch.arange(90) / 4))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.delta.weight)
        if kind == "mlp":
            self.dense = nn.Sequential(
                nn.Linear(FEATURES + NCONTEXT, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 90),
            )
        if kind == "direct":
            self.dense = nn.Sequential(
                nn.Linear(FEATURES + NCONTEXT, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, len(basis)),
            )
        if kind == "gru":
            self.rnn = nn.GRU(NCHAN, 32, batch_first=True)
            self.decode = nn.Sequential(
                nn.Linear(32 + NCONTEXT, 64), nn.SiLU(), nn.Linear(64, len(basis))
            )

    def forward(self, x):
        a, ctx = x[:, :FEATURES], x[:, FEATURES:]
        if self.kind == "mlp":
            return self.dense(x)
        if self.kind == "direct":
            return self.dense(x) @ self.basis
        if self.kind == "gru":
            _, state = self.rnn(a.reshape(-1, 10, NCHAN).flip(1))
            return self.decode(torch.cat([state[0], ctx], -1)) @ self.basis
        q = a * self.scale
        if self.kind == "plain":
            return self.delta(q) @ self.basis
        v = self.conditioner(ctx)
        if self.kind == "dynamic":
            v = v + self.storm(a[:, ::NCHAN]).tanh()
        z = self.head(v * self.reduction(q)) @ self.basis
        if self.kind in ["taper", "dynamic"]:
            z = z * self.taper
        return self.delta(q) @ self.basis + z


def loss(pred, y, loss_type):
    e = pred - y
    if loss_type == "mse":
        return e.square().mean()
    loss = (
        e[:, :3].square().mean()
        + 0.4 * e[:, 3:7].square().mean()
        + 0.6 * e.square().mean()
    )
    if loss_type != "daily":
        loss = loss + sum(
            e[:, i:j].mean(1).square().mean() * w
            for i, j, w in [(0, 30, 1.0), (0, 90, 2.0), (30, 90, 1.0)]
        )
    return loss


def net_pred(f, net, device="cpu"):
    x = make_features(f)
    corr = []
    with torch.no_grad():
        for a in torch.from_numpy(x.reshape(-1, x.shape[2])).split(8192):
            corr.append(net(a.to(device)).cpu().numpy())
    y = np.concatenate(corr).reshape(*x.shape[:2], 90)
    return np.maximum(0.0, windows(f["mu"]) + y * windows(f["scale"]))


def train(kind, seed, style, steps, batch, device):
    key = f"{kind}_{style}_{seed}_{steps}"
    dest = DEST / (key + ".pt")
    if dest.exists():
        return
    t0 = time.monotonic()
    torch.manual_seed(seed)
    net = Conditional(kind).to(device)
    rng = np.random.default_rng(seed)
    cache = np.load(DEST / "batch.npy", mmap_mode="r")
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0001)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    interim = []
    for it in range(1, steps + 1):
        data = torch.from_numpy(cache[rng.integers(len(cache), size=batch)]).to(device)
        pred = net(data[:, :-90])
        error = loss(pred, data[:, -90:], style)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        lr.step()
        if it in (100, steps // 4, steps // 2, steps):
            assert torch.isfinite(error)
            interim.append(
                [it, float(error.detach().cpu()), round(time.monotonic() - t0, 2)]
            )
    net.cpu().eval()
    tmp = dest.with_suffix(".weights.tmp")
    torch.save(net.state_dict(), tmp)
    digest = sha(tmp)
    if kind not in ["mlp", "direct", "gru"]:
        probe = torch.randn(16, FEATURES + NCONTEXT)
        probe[:, :FEATURES] = 0
        with torch.no_grad():
            assert (net(probe) == 0).all()
    rows = []
    for yr in DEV:
        for k in LAYOUTS:
            f = open_set(yr, k)
            val = assess(f, net_pred(f, net))
            rows.append(
                dict(
                    kind=kind,
                    loss=style,
                    seed=seed,
                    steps=steps,
                    batch=batch,
                    year=yr,
                    layout=k,
                    **val,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(DEST / (key + ".csv"), index=False)
    dump(
        dict(
            kind=kind,
            loss=style,
            seed=seed,
            steps=steps,
            batch=batch,
            seconds=interim[-1][-1],
            params=sum(p.numel() for p in net.parameters()),
            weight=digest,
            log=interim,
            device=device,
        ),
        DEST / (key + ".json"),
    )
    os.replace(tmp, dest)
    print(
        key,
        interim[-1][-1],
        df[["D1", "D1-30", "D1-90", "D31-90", "D30", "D90"]].mean().round(3).values,
        flush=True,
    )


def load_model(key):
    spec = json.loads((DEST / (key + ".json")).read_bytes())
    assert sha(DEST / (key + ".pt")) == spec["weight"]
    net = Conditional(spec["kind"])
    net.load_state_dict(
        torch.load(DEST / (key + ".pt"), map_location="cpu", weights_only=True)
    )
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--seed", type=int, nargs="+", default=[17, 42])
    p.add_argument(
        "--runs",
        nargs="+",
        default=[
            "plain:multi",
            "taper:multi",
            "dynamic:multi",
            "full:multi",
            "direct:multi",
            "mlp:mse",
            "gru:multi",
            "taper:daily",
        ],
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.build:
        build()
    for seed in args.seed:
        for r in args.runs:
            kind, style = r.split(":")
            train(kind, seed, style, args.steps, args.batch, args.device)
