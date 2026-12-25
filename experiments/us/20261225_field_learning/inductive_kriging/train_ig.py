"""Fit paired inductive kriging controls on CPU. Verifying sites are not read."""

import math
import argparse
import time
import gc
from functools import lru_cache
import pandas as pd
import numpy as np
import torch as t
from schedule_ig import (
    DIR,
    ARCH,
    PRIVATE,
    CONFIG,
    ROOT,
    METHODS,
    BANDWIDTHS,
    SEEDS,
    N,
    plan,
    verify,
    digest,
    read,
)
from domain import dump, table
from diffusion_model import (
    LENGTH,
    Reconstruction,
    proximity,
    units,
    training,
    estimator,
)


def signal(name):
    # The historical training arrays contain extra channels. Read channel zero only.
    raw = np.load(ARCH / f"{name}.npy", mmap_mode="r")
    return t.tensor(raw[..., 0].copy(), dtype=t.float32)


def source():
    idx = verify()
    for k in ("protocol.json", "diffusion_model.py", "schedule_ig.py", "train_ig.py"):
        p = DIR / k
        idx[p.relative_to(ROOT).as_posix()] = digest(p)
    return dict(
        inputs=idx,
        steps=N,
        seeds=SEEDS,
        methods=METHODS,
        bandwidths=BANDWIDTHS,
        torch=str(t.__version__),
        threads=t.get_num_threads(),
        device="cpu",
    )


@lru_cache(maxsize=1)
def dataset():
    geom = np.load(ARCH / "geometry.npz")
    cfg = read(CONFIG)
    hours = np.load(ARCH / "hours.npy")
    origin = t.tensor(cfg["origins"], dtype=t.long)
    assert origin.min() >= 429528 and origin.max() < 438288
    layouts = {
        k: t.tensor(v, dtype=t.long)
        for k, v in cfg["split"]["layouts"].items()
        if k.endswith("_0.2")
    }
    assert len(layouts) == 3
    assert all(set(v.tolist()) <= set(cfg["split"]["fit"]) for v in layouts.values())
    return (
        t.tensor(geom["train"]),
        t.tensor(geom["dev"]),
        signal("train"),
        signal("dev"),
        origin - int(hours[0]),
        layouts,
    )


def fold_paths(method, km, seed):
    d = PRIVATE / f"{method}_{km}_{seed}"
    return d / "weights.pt", d / "record.json", d / "curve.csv", d / "dev.npz"


def batches(seed, n):
    ids, visible, q, ts, info = plan(seed, n)
    lengths = visible.sum(2).max(1)
    return tuple(t.tensor(v, dtype=t.long) for v in (ids, q, ts)) + (
        t.tensor(visible),
        lengths,
        info,
    )


@t.inference_mode()
def development(net, method, km):
    g, q, source, obs, ts, layouts = dataset()
    y = obs[ts].numpy().astype(float)
    outcomes = []
    report = []
    for label, refs in layouts.items():
        out = []
        for i in ts.split(6):
            x = source[i[:, None, None] + t.arange(1 - LENGTH, 1), refs[:, None]]
            available = t.ones(x.shape[:2], dtype=t.bool)
            _, p = estimator(
                net,
                available,
                x,
                g[refs].expand(len(i), -1, -1),
                q.expand(len(i), -1, -1),
                km,
                method,
            )
            out.append(p.numpy())
        pred = np.concatenate(out)
        assert np.isfinite(pred).all()
        keep = np.isfinite(y).any(0)
        score = np.sqrt(np.nanmean((pred[:, keep] - y[:, keep]) ** 2, 0)).mean()
        report.append(
            dict(
                layout=label,
                rmse=float(score),
                sites=int(keep.sum()),
                records=int(np.isfinite(y).sum()),
            )
        )
        outcomes.append(pred)
    return np.stack(outcomes), report


def fit(seed, method, km, schedule, n=N):
    state, receipt, log, dev = fold_paths(method, km, seed)
    if n == N and receipt.exists():
        old = read(receipt)
        for p, k in ((state, "weights"), (log, "curve"), (dev, "valid")):
            assert digest(p) == old[k]
        return old
    t.manual_seed(seed)
    model = Reconstruction()
    opt = t.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    c, q, issue, observed, length, info = schedule
    g, _, z, _, _, _ = dataset()
    A = proximity(g, km)
    scale = units(g, method)
    lag = t.arange(1 - LENGTH, 1)
    curve = []
    tic = last = time.monotonic()
    history = 0
    count = 0
    for j in range(n):
        width = int(length[j])
        ids = t.cat([c[j, :, :width], q[j]], dim=1)
        mask = t.cat([observed[j, :, :width], t.ones_like(q[j], dtype=t.bool)], 1)
        x = z[issue[j, :, None, None] + lag, ids[:, :, None]]
        affinity = A[ids[:, :, None], ids[:, None]]
        opt.zero_grad(set_to_none=True)
        score, _, valid = training(model, x, mask, width, affinity, scale[ids])
        score.backward()
        norm = t.nn.utils.clip_grad_norm_(
            model.parameters(), 2, error_if_nonfinite=True
        )
        rate = (
            0.001 * min(1.0, (j + 1) / 500) * (0.55 + 0.45 * math.cos(math.pi * j / N))
        )
        opt.param_groups[0]["lr"] = rate
        opt.step()
        history += int(valid[:, :width].sum())
        count += int(valid[:, width:].sum())
        if (j + 1) % 1000 == 0 or j + 1 == n:
            tick = time.monotonic()
            curve.append(
                dict(
                    step=j + 1,
                    rate=rate,
                    loss=float(score.detach()),
                    norm=norm.item(),
                    seconds=tick - last,
                )
            )
            assert math.isfinite(curve[-1]["loss"])
            print(
                method,
                km,
                seed,
                j + 1,
                round(curve[-1]["loss"], 6),
                round(tick - last, 2),
                flush=True,
            )
            last = tick
    seconds = time.monotonic() - tic
    if n < N:
        return None
    preds, stats = development(model.eval(), method, km)
    state.parent.mkdir(exist_ok=True, parents=True)
    assert not state.exists() and not log.exists() and not dev.exists()
    t.save(model.state_dict(), state)
    np.savez(dev, p=preds)
    table(log, pd.DataFrame(curve))
    rec = dict(
        **info,
        method=method,
        scale=km,
        parameters=sum(p.numel() for p in model.parameters()),
        fit_seconds=seconds,
        reference_valid=history,
        masked_valid=count,
        development=stats,
        weights=digest(state),
        curve=digest(log),
        valid=digest(dev),
        lock=digest(PRIVATE / "lock.json"),
    )
    dump(receipt, rec)
    print(
        method, km, seed, "development", np.mean([x["rmse"] for x in stats]), flush=True
    )
    return rec


def run(check=False):
    print(t.get_num_threads(), t.__version__, flush=True)
    meta = source()
    if not check:
        dump(PRIVATE / "lock.json", meta)
    rows = []
    fits = []
    for seed in SEEDS:
        n = 320 if check else N
        jobs = batches(seed, n)
        print(jobs[-1], flush=True)
        for bandwidth in BANDWIDTHS:
            for name in METHODS:
                rec = fit(seed, name, bandwidth, jobs, n)
                if check:
                    return
                for val in rec["development"]:
                    rows.append(dict(seed=seed, method=name, scale=bandwidth, **val))
                fits.append({k: v for k, v in rec.items() if k != "development"})
                gc.collect()
        del jobs
    table(DIR / "fits.csv", pd.DataFrame(fits))
    panel = pd.DataFrame(rows)
    table(DIR / "development.csv", panel)
    summary = panel.groupby(["method", "scale"]).rmse.mean().reset_index()
    summary["selected"] = ~summary.sort_values(["method", "rmse", "scale"]).duplicated(
        "method"
    )
    assert summary.selected.sum() == 2
    table(DIR / "selection.csv", summary)
    dump(DIR / "training_lock.json", meta)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    t.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "train"])
    run(parser.parse_args().action == "check")
