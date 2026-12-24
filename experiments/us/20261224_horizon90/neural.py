"""Conditional short-range response, unconstrained long neural controls and matched ablations."""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from bank import NCHAN
from compare import assess, windows
from daily import HERE, LAYOUTS, OUT, dump, sha
from filters import direct, indices, pooled
from state import DEV, FIT, get
from torch import nn

NET = OUT / "adaptive"
HIST = 14 * NCHAN
CONTEXT = 24
NCOL = HIST + CONTEXT
H = 7
VARS = [
    "joint",
    "weather",
    "static",
    "no_land",
    "no_density",
    "no_hour",
    "no_direction",
    "hour_only",
    "clock",
    "direct",
    "mlp",
    "gru",
    "conditional90",
    "today",
    "today_daily",
    "today_radial",
    "today_land_off",
    "today_support_off",
    "today_static",
    "today_simple",
    "today_no_bias",
    "today_ns_daily",
    "today_ns_radial",
    "today_ns_noland",
    "today_ns_noclock",
    "today_ns_fixed",
    "today_ns_local",
]
WHOLE = ["direct", "mlp", "gru", "conditional90"]


def features(f):
    n, m = f["bank"].shape[:2]
    # Ten exclusive daily bins, then four trailing hourly departures.
    a = np.concatenate([f["bank"], f["tail"]], axis=2).reshape(n, m, HIST)
    g = f["coords"].copy()
    g = (g - np.array([0.85, 0, 0.1, 1.25, 1.1, 0, 0, 0])) * np.array(
        [1.25, 3, 1.7, 1.0, 3.0, 7.0, 7.0, 3.0]
    )
    d = (f["density"] - np.array([2.0, 0, 0.45, 2.0])) * np.array([1.0, 2.0, 2.0, 1.0])
    u = (f["aux"] - np.array([0.9, 0.9, 0.9, 0.9, 0.9, 1.0])) * np.array(
        [3.0, 3.0, 3.0, 3.0, 3.0, 2.0]
    )
    w = f["orig"][:, None] * np.pi * 2 / 365.2425 * np.arange(1, 3)
    cyc = np.concatenate([np.sin(w), np.cos(w)], axis=-1)
    ctx = np.concatenate(
        [
            np.broadcast_to(g[None], (n, m, 8)),
            u,
            d,
            np.broadcast_to(cyc[:, None], (n, m, 4)),
            (f["mu"][:n, :, None] - 80) / 50.0,
            (f["scale"][:n, :, None] - 30) / 15.0,
        ],
        axis=-1,
    )
    assert ctx.shape[-1] == CONTEXT and np.isfinite(ctx).all()
    return np.concatenate([a, np.clip(ctx, -3, 3)], axis=-1).astype("f4")


def newcache():
    NET.mkdir(exist_ok=True, parents=True)
    counts = pd.read_csv(HERE / "moment_inputs.csv")
    p = NET / "training.npy"
    mem = np.lib.format.open_memmap(
        p.with_suffix(".tmp.npy"),
        "w+",
        dtype="f4",
        shape=(int(counts.n.sum()), NCOL + 90),
    )
    offset = 0
    for yr in FIT:
        for key in LAYOUTS:
            f = get(yr, key)
            y = windows(f["labels"])
            ok = np.isfinite(y).all(-1)
            x = features(f)[ok]
            y = (y[ok] - windows(f["mu"])[ok]) / windows(f["scale"])[ok]
            mem[offset : offset + len(y), :NCOL] = x
            mem[offset : offset + len(y), NCOL:] = y
            offset += len(y)
        assert offset == counts.loc[counts.year <= yr, "n"].sum()
        print(yr, offset, flush=True)
    mem.flush()
    del mem
    os.replace(p.with_suffix(".tmp.npy"), p)
    dump(dict(rows=offset, cols=NCOL + 90, sha256=sha(p)), NET / "cache.json")


def buffers(kind, st):
    radial = kind in ("no_direction", "today_radial", "today_ns_radial")
    day, hour = indices(st, not radial)
    nb = 1 if kind == "hour_only" or kind.startswith("today") else 4
    use_hours = kind not in ("no_hour", "today_daily", "today_ns_daily")
    if kind == "today_ns_local":
        day, hour = day[:, :1], hour[:, :1]
    ix = np.r_[day[:nb].ravel(), hour.ravel()] if use_hours else day[:nb].ravel()
    if kind in WHOLE:
        ix = np.arange(HIST)
    base = direct(st, end=nb, hours=use_hours, directions=not radial)
    if kind == "today_ns_local":
        from filters import fit

        base = fit(st, [day[0], hour.ravel()], [0.015, 0.005])
    ctx = np.arange(18)
    if kind.startswith("today"):
        ctx = np.arange(CONTEXT)
        if kind == "today_land_off":
            ctx = ctx[8:]
        if kind == "today_support_off" or kind.startswith("today_ns_"):
            ctx = np.r_[ctx[:8], ctx[18:]]
        if kind == "today_ns_noland":
            ctx = ctx[8:]
        if kind == "today_ns_noclock":
            ctx = ctx[:8]
        if kind == "today_simple":
            ctx = np.array([], dtype="i8")
        if kind == "today_radial":
            ctx = np.delete(ctx, [11, 12])
    elif kind == "weather":
        ctx = np.array([], dtype="i8")
    elif kind == "no_land":
        ctx = np.arange(8, 18)
    elif kind == "no_density":
        ctx = np.arange(8)
    elif kind == "clock" or kind in WHOLE:
        ctx = np.arange(CONTEXT)
    return (
        torch.tensor(ix, dtype=torch.long),
        torch.tensor(HIST + ctx, dtype=torch.long),
        torch.tensor(base[ix, :H], dtype=torch.float32),
    )


class Response(nn.Module):
    """A ridge prediction plus a low-rank conditional correction, both zero at zero anomalies."""

    def __init__(self, kind, st, rank=48):
        super().__init__()
        self.kind = kind
        assert kind in VARS
        ix, cx, w = buffers(kind, st)
        self.register_buffer("ix", ix)
        self.register_buffer("cx", cx)
        self.register_buffer("w", w)
        if kind in ("mlp", "direct"):
            self.dense = nn.Sequential(
                nn.Linear(NCOL, 96),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(96, 64),
                nn.SiLU(),
                nn.Linear(64, 90),
            )
        elif kind == "gru":
            self.enc = nn.GRU(NCHAN, 48, batch_first=True)
            self.dense = nn.Sequential(
                nn.Linear(48 + CONTEXT, 64),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(64, 90),
            )
        else:
            self.obs = nn.Linear(len(ix), rank, bias=False)
            self.gate = nn.Linear(
                len(cx)
                + (
                    0
                    if kind in ("static", "today_static", "today_ns_fixed")
                    else len(ix)
                ),
                rank,
                bias=kind != "today_no_bias",
            )
            self.out = nn.Linear(rank, 90 if kind in WHOLE else H, bias=False)
            self.drop = nn.Dropout(0.1)
            nn.init.zeros_(self.out.weight)

    def forward(self, x):
        a = x.index_select(1, self.ix)
        context = x.index_select(1, self.cx)
        if self.kind in ["direct", "mlp"]:
            return self.dense(x)
        if self.kind == "gru":
            days = a[:, : 10 * NCHAN].reshape(-1, 10, NCHAN).flip(1)
            hours = a[:, 10 * NCHAN :].reshape(-1, 4, NCHAN).flip(1)
            _, z = self.enc(torch.cat([days, hours], 1))
            return self.dense(torch.cat([z[0], context], 1))
        obs = self.obs(a)
        g = (
            context
            if self.kind in ("static", "today_static", "today_ns_fixed")
            else torch.cat([a, context], 1)
        )
        delta = self.out(self.drop(obs * torch.tanh(self.gate(g))))
        if self.kind == "conditional90":
            return delta
        return a @ self.w + delta


def criterion(pred, truth, kind):
    e = pred - truth[:, : pred.shape[-1]]
    if kind == "mlp":
        return e.square().mean()
    part = (
        e[:, :1].square().mean()
        + e[:, 1:3].square().mean()
        + 0.5 * e[:, 3:7].square().mean()
        + 0.5 * e[:, 1:7].mean(1).square().mean()
    )
    if kind in WHOLE:
        part = (
            part
            + e.square().mean()
            + e[:, :30].mean(1).square().mean()
            + 2 * e.mean(1).square().mean()
            + e[:, 30:].mean(1).square().mean()
        )
    return part


def forward(f, model):
    x = features(f)
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        yt = [
            model(v.to(device)).cpu().numpy()
            for v in torch.from_numpy(x.reshape(-1, NCOL)).split(8192)
        ]
    return np.concatenate(yt).reshape(*x.shape[:2], -1)


def preview(f, model, base):
    y = forward(f, model)
    if y.shape[-1] == H:
        x = features(f)
        raw = x[:, :, :HIST] @ base[:HIST].astype("f4")
        raw[:, :, H:] *= np.exp(-np.arange(1, 91 - H) / 4.0)
        raw[:, :, :H] = y
        y = raw
    return np.maximum(0.0, windows(f["mu"]) + y * windows(f["scale"]))


def load_net(name, st=None):
    row = json.loads((NET / (name + ".json")).read_bytes())
    p = NET / (name + ".pt")
    if sha(p) != row["sha256"]:
        raise ValueError("unverified weights")
    net = Response(row["kind"], pooled() if st is None else st, rank=row["rank"])
    net.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
    return net.eval()


def train(kind, seed, steps, batch, device, rank, cache, st):
    name = f"{kind}_{rank}_{seed}_{steps}"
    p = NET / (name + ".pt")
    if p.exists():
        load_net(name, st)
        return
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    net = Response(kind, st, rank).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=0.00006
    )
    logs = []
    t0 = time.monotonic()
    for it in range(1, steps + 1):
        sample = torch.from_numpy(cache[rng.integers(len(cache), size=batch)]).to(
            device
        )
        opt.zero_grad(set_to_none=True)
        y = net(sample[:, :NCOL])
        loss = criterion(y, sample[:, NCOL:], kind)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        scheduler.step()
        if it in (1, steps // 8, steps // 4, steps // 2, steps):
            assert torch.isfinite(loss)
            logs.append([it, float(loss.detach()), round(time.monotonic() - t0, 3)])
    net.cpu().eval()
    tmp = p.with_suffix(".part")
    torch.save(net.state_dict(), tmp)
    if kind not in WHOLE:
        sample = torch.randn(16, NCOL)
        sample[:, :HIST] = 0
        with torch.inference_mode():
            assert net(sample).abs().max().item() == 0.0
    ans = []
    base = direct(st, end=4)
    for yr in DEV:
        for key in LAYOUTS:
            f = get(yr, key)
            results = assess(f, preview(f, net, base))
            ans.append(
                dict(
                    kind=kind,
                    seed=seed,
                    rank=rank,
                    steps=steps,
                    year=yr,
                    layout=key,
                    **results,
                )
            )
    df = pd.DataFrame(ans)
    df.to_csv(NET / (name + ".csv"), index=False)
    dump(
        dict(
            kind=kind,
            rank=rank,
            seed=seed,
            steps=steps,
            batch=batch,
            device=device,
            sha256=sha(tmp),
            params=sum(v.numel() for v in net.parameters()),
            log=logs,
        ),
        NET / (name + ".json"),
    )
    os.replace(tmp, p)
    print(
        name,
        logs[-1][-1],
        df[["D1", "D2-7", "D30", "D90", "D1-30", "D1-90", "D31-90"]]
        .mean()
        .round(3)
        .tolist(),
        flush=True,
    )


def summarize():
    for path, fn, hashkey in [
        (NET, "adaptive", "sha256"),
        (OUT / "learned", "pilot", "weight"),
    ]:
        rows = []
        scores = []
        for p in sorted(path.glob("*.pt")):
            item = json.loads(p.with_suffix(".json").read_bytes())
            assert sha(p) == item[hashkey]
            log = item.pop("log")
            item["time_s"] = log[-1][-1]
            item["model"] = p.stem
            item["last_batch_loss"] = log[-1][1]
            rows.append(item)
            scores.append(pd.read_csv(p.with_suffix(".csv")).assign(model=p.stem))
        pd.DataFrame(rows).to_csv(HERE / (fn + "_runs.csv"), index=False)
        pd.concat(scores).to_csv(
            HERE / (fn + "_dev.csv"), index=False, float_format="%.7f"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=768)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42])
    parser.add_argument("--runs", nargs="+", default=VARS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.build:
        newcache()
    cache = np.load(NET / "training.npy", mmap_mode="r")
    st = pooled()
    assert len(cache) == st["n"]
    print("training", args.device, len(cache), args.runs, flush=True)
    for seed in args.seeds:
        for k in args.runs:
            train(k, seed, args.steps, args.batch, args.device, args.rank, cache, st)
    summarize()
