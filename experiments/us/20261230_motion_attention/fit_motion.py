"""Serial local CUDA fits on newly generated fields. No GNSS imports."""

import argparse
import hashlib
import json
import math
import subprocess
import time

import numpy as np
import torch as t

from motion import ARMS, BACKBONES, core_sha256, expand, make
from world import (
    HERE,
    OUT,
    MEAN,
    PLAN,
    PRIOR,
    lock,
    order,
    sha,
    training_cases,
    write_json,
)

STEPS = PLAN["fitting"]["steps"]
BATCH = PLAN["fitting"]["batch"]
PERIOD = PLAN["fitting"]["monitor_every"]
SEEDS = tuple(PLAN["fitting"]["seeds"])


def guard():
    while True:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        temp = int(raw.splitlines()[0])
        if temp < 85:
            return temp
        print("Thermal pause", temp, flush=True)
        time.sleep(45)


def source():
    return {
        **{
            p: sha(HERE / p)
            for p in (
                "world.py",
                "motion.py",
                "fit_motion.py",
                "protocol.json",
                "architecture.json",
            )
        },
        "base": sha(PRIOR / "real_models.py"),
        "export": core_sha256,
    }


def digest(items):
    h = hashlib.sha256()
    for name, tensor in sorted(items.items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, a.shape, a.dtype.str]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def data(seed, monitor=False, device="cuda"):
    rows = []
    for grid, b in training_cases(seed, monitor):
        rows.append(
            (
                b.obs,
                np.broadcast_to(grid.xy, (len(b.obs), 16, 2)),
                np.broadcast_to(grid.q, (len(b.obs), 8, 2)),
                b.issue,
                b.target.astype("f4"),
            )
        )
    idx = order(seed, sum(len(r[0]) for r in rows), monitor)
    cpu = [
        t.from_numpy(np.ascontiguousarray(np.concatenate(a)[idx])) for a in zip(*rows)
    ]
    return [v.to(device) for v in cpu], digest(dict(enumerate(cpu)))


def step(net, opt, buf):
    opt.zero_grad(set_to_none=True)
    pred = net(*expand(*buf[:-1]))[0]
    loss = (pred - (buf[-1] - MEAN) / 45).square().mean() + 0.35 * net.penalty
    loss.backward()
    norm = t.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
    return loss.detach(), norm


def record(net, opt, buf):
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            step(net, opt, buf)
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        vals = step(net, opt, buf)
    return graph, vals


@t.no_grad()
def monitor(net, dev):
    net.eval()
    values = []
    for i in range(0, len(dev[0]), 16):
        *obs, y = [v[i : i + 16] for v in dev]
        pred = net(*expand(*obs))[0] * 45 + MEAN
        values.append((pred - y).square().mean(1))
    net.train()
    return t.cat(values).mean(0).sqrt().tolist()


def folder(backbone, arm, seed):
    return OUT / "synthetic" / f"{backbone}_{arm}_{seed}"


def load_json(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify(path):
    rec = load_json(path / "receipt.json")
    if rec["lock"] != sha(path / "lock.json") or rec["checkpoint"] != sha(
        path / "last.pt"
    ):
        raise RuntimeError("Invalid receipt")
    info = load_json(path / "lock.json")
    if info["source"] != source() or rec["updates"] != STEPS:
        raise RuntimeError("Source or update count changed")
    return {**info, **rec}


def train(backbone, arm, seed, train_set, dev_set, limit):
    path = folder(backbone, arm, seed)
    if (path / "receipt.json").is_file():
        verify(path)
        return
    tr, h1 = train_set
    dev, h2 = dev_set
    t.manual_seed(seed)
    t.cuda.reset_peak_memory_stats()
    net = make(backbone, arm)
    root = getattr(net, "base", net)
    spec = dict(
        source=source(),
        backbone=backbone,
        arm=arm,
        seed=seed,
        train=h1,
        monitor=h2,
        initial=digest(net.state_dict()),
        initial_native=digest(root.state_dict()),
        steps=STEPS,
        batch=BATCH,
        parameters=sum(p.numel() for p in net.parameters()),
        gpu=t.cuda.get_device_name(),
        torch=str(t.__version__),
    )
    h = lock(path / "lock.json", spec)
    print(path.name, "start", guard(), "C", flush=True)
    net.cuda()
    opt = t.optim.AdamW(net.parameters(), lr=3e-4, fused=True)
    ckpt = path / "last.pt"
    saved = 0
    curve = []
    if ckpt.exists():
        state = t.load(ckpt, map_location="cpu", weights_only=True)
        assert state["lock"] == h
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        saved, curve = state["step"], state["curve"]
        assert [r["step"] for r in curve] == list(range(PERIOD, saved + 1, PERIOD))
        print(path.name, "resume", saved, flush=True)
    if saved < limit:
        buf = [v[:BATCH].clone() for v in tr]
        graph, vals = record(net, opt, buf)
        tick = time.monotonic()
        for i in range(saved, limit):
            for b, x in zip(buf, tr):
                b.copy_(x[i * BATCH : (i + 1) * BATCH])
            opt.param_groups[0]["lr"] = (
                3e-4
                * min((i + 1) / 250, 1.0)
                * (0.05 + 0.475 * (1 + math.cos(math.pi * i / STEPS)))
            )
            graph.replay()
            if (i + 1) % 50 == 0 and not all(math.isfinite(float(z)) for z in vals):
                raise FloatingPointError(i + 1)
            opt.step()
            if (i + 1) % PERIOD:
                continue
            rmse = monitor(net, dev)
            if not np.isfinite(rmse).all():
                raise FloatingPointError("nonfinite monitor")
            row = dict(
                step=i + 1,
                rmse=rmse,
                loss=float(vals[0]),
                grad=float(vals[1]),
                seconds=time.monotonic() - tick,
                peak_bytes=t.cuda.max_memory_allocated(),
                temperature=guard(),
            )
            curve.append(row)
            temp = ckpt.with_suffix(".tmp")
            t.save(
                dict(
                    step=i + 1,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    curve=curve,
                    lock=h,
                ),
                temp,
            )
            temp.replace(ckpt)
            write_json(path / "curve.json", curve)
            print(
                path.name,
                i + 1,
                round(rmse[0], 4),
                round(row["seconds"], 2),
                "s",
                row["temperature"],
                "C",
                flush=True,
            )
            tick = time.monotonic()
    if limit == STEPS:
        assert curve[-1]["step"] == STEPS
        write_json(
            path / "receipt.json",
            dict(
                lock=h,
                checkpoint=sha(ckpt),
                updates=STEPS,
                measured_seconds=sum(r["seconds"] for r in curve),
                peak_bytes=max(r["peak_bytes"] for r in curve),
                max_temp=max(r["temperature"] for r in curve),
                rmse=curve[-1]["rmse"],
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pilot", action="store_true", help="first 500 updates, resume in full run"
    )
    args = p.parse_args()
    t.set_num_threads(1)
    if not t.cuda.is_available():
        raise RuntimeError("local CUDA required")
    dev = data(7201, True)
    for seed in SEEDS[:1] if args.pilot else SEEDS:
        training = data(seed)
        print("training digest", seed, training[1], flush=True)
        for backbone in BACKBONES:
            for arm in ("signed",) if args.pilot else ARMS:
                train(
                    backbone, arm, seed, training, dev, PERIOD if args.pilot else STEPS
                )
                t.cuda.empty_cache()


if __name__ == "__main__":
    main()
