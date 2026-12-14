"""Local fixed-budget paired screen. Does not touch prior weights."""

import time
import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field.v32 import ScaleGraph, ARMS
from v32_prepare import CACHE, CFG, Path

OUT = Path("experiments/us/20261214_v32")
MEAN, STD = [CFG["normalization"][k][0] for k in ("mean", "std")]
STEPS = 1600


def block(i):
    f = np.load(CACHE / f"block{i}.npz")
    x, y, g, q, edges, t = [
        torch.as_tensor(f[k], device="cuda")
        for k in ("x", "y", "geo", "query", "edge", "issue")
    ]
    d = torch.cdist(q[:, :2], q[:, :2]) * 1000
    a, b = torch.where(torch.triu((d > 0) & (d < 50), 1))
    return x, y, g, q, edges, t, a, b, d[a, b]


def fit(net, seed, blocks):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
    trace = []
    for step in range(STEPS):
        x, y, g, q, edge, t, i, j, d = blocks[step % 6]
        ix, h = torch.as_tensor(rng.integers([len(x), 7], size=(4, 2)), device="cuda").T
        pred, bg, res, _ = net(x[ix], g, q, edge, t[ix], h, True)
        target = (y[ix, :, h] - MEAN) / STD
        mask = target.isfinite()
        err = pred - target.nan_to_num()

        def mse(v, m):
            return (v.square() * m).sum() / m.sum().clamp_min(1)

        pair = mask[:, i] & mask[:, j]
        common = (err[:, i] + err[:, j]) * 0.5
        loss = (
            mse(err, mask)
            + 0.35 * mse(common, pair)
            + 0.25 * mse(err[:, i] - err[:, j], pair)
        )
        if net.split:
            loss = (
                loss
                + 0.08 * mse(bg[:, i] - bg[:, j], pair)
                + 0.04
                * mse((res * mask).sum(1) / mask.sum(1).clamp_min(1), mask.any(1))
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        schedule.step()
        trace.append(loss.detach())
    trace = torch.stack(trace).cpu().numpy()
    assert np.isfinite(trace).all()
    return trace.reshape(8, -1).mean(1)


@torch.no_grad()
def evaluate(net, blocks, seed, name):
    rows = []
    for k, (x, y, g, q, edge, t, i, j, d) in enumerate(blocks):
        for h in range(7):
            outputs = [
                net(v, g, q, edge, s, torch.full_like(s, h), True)
                for v, s in zip(x.split(16), t.split(16))
            ]
            pred, bg, res, wt = [torch.cat(z).cpu().numpy() for z in zip(*outputs)]
            err = pred * STD + MEAN - y[:, :, h].cpu().numpy()
            assert np.isfinite(pred).all()
            row = dict(model=name, seed=seed, layout=k, h=h)

            def macro(e):
                count = np.isfinite(e).sum(0)
                return np.sqrt(np.nansum(e**2, 0)[count > 0] / count[count > 0]).mean()

            row["site"] = macro(err)
            for key, take in [("near", d < 10), ("mid", d >= 10)]:
                u, v = i[take].cpu().numpy(), j[take].cpu().numpy()
                row[key] = macro(err[:, u] - err[:, v])
                row[key + "_common"] = macro((err[:, u] + err[:, v]) / 2)
            row["old_mass"] = wt[..., 8:].sum(-1).mean()
            rows.append(row)
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    blocks = [block(i) for i in range(9)]
    rows, logs = [], []
    for seed in [17, 42]:
        for arm in ("single", "split", "tp", "memory", "terrain", "full"):
            start = time.time()
            torch.manual_seed(seed)
            net = ScaleGraph(arm).cuda()
            trace = fit(net, seed, blocks[:6])
            torch.save(net.state_dict(), CACHE / f"{arm}_{seed}.pt")
            result = evaluate(net.eval(), blocks[6:], seed, arm)
            rows.extend(result)
            logs.extend(
                dict(model=arm, seed=seed, step=(i + 1) * 200, loss=x)
                for i, x in enumerate(trace)
            )
            pd.DataFrame(logs).to_csv(OUT / "training.csv", index=False)
            pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
            print(
                seed,
                arm,
                round(time.time() - start, 1),
                trace[[0, -1]],
                pd.DataFrame(result).groupby("h").site.mean().round(3).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    main()
