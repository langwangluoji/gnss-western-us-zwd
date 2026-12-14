"""Bounded G0/G1 runner, local data and weights only."""

import sys, time, json
import torch
import numpy as np
import pandas as pd
from terrain_cache import RUN, OUT, SPEC, CACHE, checksum, describe, profile, DATA, ROOT
from gnss_field.ground_field.terrain import TerrainGraph, axis_features, directional
from v32_screen import block, evaluate, MEAN, STD

STEPS = SPEC["screen"]["steps"]


def prepare(i, patches, edges):
    x, y, g, q, old, t, a, b, d = block(i)
    ids = np.load(RUN / f"ids{i}.npz")
    c, u = ids["c"], ids["q"]

    def gpu(z):
        return torch.as_tensor(z, device="cuda")

    p = gpu(patches[np.r_[c, u]])
    axis = axis_features(p)

    def make(target, idx, ax, old):
        e = gpu(edges[np.ix_(idx, c)])
        dist = (target[:, None, :2] - g[None, :, :2]).norm(dim=-1) * 1000
        return dist, (e, old, directional(g, target, e, ax))

    ds, es = make(g, c, axis[: len(c)], old)
    ds.fill_diagonal_(torch.inf)
    dq, eq = make(q, u, axis[len(c) :], None)
    dist = (q[:, None, :2] - q[None, :, :2]).norm(dim=-1) * 1000
    a, b = torch.where(torch.triu((dist > 0) & (dist < 50), 1))
    return x[:, :, :5].contiguous(), y, g, q, (ds, dq, es, eq, p), t, a, b, dist[a, b]


def select(edge, s, q):
    ds, dq, es, eq, p = edge

    def take(t, idx):
        return tuple(None if v is None else v[idx][:, s] for v in t)

    return (
        ds[s][:, s],
        dq[q][:, s],
        take(es, s),
        take(eq, q),
        torch.cat([p[: len(ds)][s], p[len(ds) :][q]]),
    )


def atom(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2, default=float))
    temp.replace(file)


def fit(net, seed, blocks, steps, name):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
    trace = []
    start = time.monotonic()
    for step in range(steps):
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
            + 0.08 * mse(bg[:, i] - bg[:, j], pair)
            + 0.04 * mse((res * mask).sum(1) / mask.sum(1).clamp_min(1), mask.any(1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        trace.append(loss.detach())
        if step == 0 or (step + 1) % 100 == 0:
            last = float(torch.stack(trace[-100:]).mean())
            status = dict(
                arm=name,
                seed=seed,
                step=step + 1,
                loss=last,
                elapsed=time.monotonic() - start,
            )
            print(status, flush=True)
            atom(RUN / "live.json", status)
    return torch.stack(trace).cpu().numpy()


@torch.no_grad()
def benchmark(net, b):
    x, y, g, q, e, t, *_ = b
    ix = torch.arange(1000, device="cuda") % len(q)
    e = select(e, torch.arange(len(g), device="cuda"), ix)

    def call():
        return net(x[:1], g, q[ix], e, t[:1], torch.full_like(t[:1], 6))

    call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        assert call().isfinite().all()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 200


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    patches = np.load(RUN / "patch.npy")
    edges = np.load(RUN / "edges.npy")
    blocks = [prepare(i, patches, edges) for i in range(9)]
    if sys.argv[1] == "check":
        from terrain_verify import verify

        verify(blocks, patches, edges)
        torch.manual_seed(17)
        net = TerrainGraph(SPEC["arms"]["A"]).cuda()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss = fit(net, 17, blocks, 5, "G0")
        elapsed = time.perf_counter() - start
        stats = dict(
            loss=loss.tolist(),
            seconds_per_step=elapsed / 5,
            query1000_ms=benchmark(net, blocks[6]),
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            cache_bytes=edges.nbytes + patches.nbytes,
            design_sha256=checksum(OUT / "design.json"),
        )
        atom(RUN / "g0.json", stats)
        print(stats)
        return
    assert sys.argv[1] == "screen"
    assert json.loads((RUN / "g0.json").read_text())["design_sha256"] == checksum(
        OUT / "design.json"
    )
    results = []
    for name, options in SPEC["arms"].items():
        for seed in SPEC["seeds"]:
            key = f"{name}_{seed}"
            receipt = RUN / (key + ".json")
            if not receipt.exists():
                torch.manual_seed(seed)
                net = TerrainGraph(options).cuda()
                weight = RUN / (key + ".pt")
                if weight.exists():
                    net.load_state_dict(torch.load(weight, weights_only=True))
                    trace = np.load(RUN/(key+"_loss.npy"))
                    assert trace.shape == (40,) and np.isfinite(trace).all()
                else:
                    trace = fit(net, seed, blocks, STEPS, name).reshape(-1,100).mean(1)
                    np.save(RUN/(key+"_loss.npy"),trace)
                    temp = weight.with_suffix(".partial")
                    torch.save(net.state_dict(), temp)
                    temp.replace(weight)
                rows = evaluate(net.eval(), blocks[6:], seed, name)
                atom(
                    receipt,
                    dict(
                        scores=rows,
                        loss=trace.tolist(),
                        query1000_ms=benchmark(net, blocks[6]),
                    ),
                )
                del net
            results.extend(json.loads(receipt.read_text())["scores"])
            pd.DataFrame(results).to_csv(RUN / "scores.csv", index=False)
    atom(RUN / "live.json", dict(state="finished", groups=len(results) // 21))


if __name__ == "__main__":
    run()
