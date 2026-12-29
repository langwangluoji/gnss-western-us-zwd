"""GPU entry for the paired planar field models. All data are synthetic."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"

import numpy as np
import torch as t

from planar_field import GAPS, HOURS, MEAN, NETWORKS, mixed_samples
from real_models import BACKBONES, core_sha256, make

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts" / "ground_field_v2" / "attention_field" / "planar"
SEEDS = (17, 42)
VARIANTS = ("C", "D")
STEPS = 5000
BATCH = 4


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")
    temp.replace(path)


def signature():
    names = ["planar_field.py", "planar.py", "real_models.py", "planar_design.json"]
    return {**{name: sha(HERE / name) for name in names}, "exported_core": core_sha256}


def hardware_guard():
    while True:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"
        ], text=True)
        if int(raw.splitlines()[0]) < 85:
            return
        print("GPU >= 85 C; cooling 45s", flush=True)
        time.sleep(45)


def dataset(split, seed, device, total):
    """Precompute compact, independent episodes. No RNG consumed in training."""
    templates = range(12) if split == "train" else (20, 21)
    cases = [(k, net, gap) for k in templates for net in NETWORKS for gap in GAPS]
    base, extra = divmod(total, len(cases))
    if base == 0:
        raise ValueError("At least one draw required for each template")
    rows = []
    for j, (k, net, gap) in enumerate(cases):
        n = base + int(j < extra)
        grid, batch = mixed_samples(k, net, gap, split, seed, n)
        rows.append((batch.obs, np.broadcast_to(grid.xy, (n, 24, 2)),
                     np.broadcast_to(grid.q, (n, 8, 2)), batch.issue, batch.latent))
    order = np.random.default_rng([193, seed, int(split == "monitor")]).permutation(total)
    arrays = []
    digest = hashlib.sha256()
    for field in zip(*rows):
        a = np.concatenate(field)[order]
        a = np.ascontiguousarray(a, dtype=np.int64 if a.ndim == 1 else np.float32)
        digest.update(a.tobytes())
        arrays.append(t.from_numpy(a).to(device))
    return tuple(arrays), digest.hexdigest()


def expand(obs, xy, q, issue):
    """Map B x 24 x 14 reports to the common 64 x 337 model interface."""
    n = obs.size(0)
    x = obs.new_full((n, 64, 337), float("nan"))
    x[:, :24, -25] = obs[:, :, 0]
    x[:, :24, -13:] = obs[:, :, 1:]
    g = obs.new_zeros((n, 64, 8))
    g[:, :24, :2] = xy / 1000
    query = obs.new_zeros((n, q.size(1), 8))
    query[..., :2] = q / 1000
    active = x.isfinite().any(-1)
    return x, g, query, active, issue


def loss_for(model, compact):
    *args, target = compact
    pred = model(*expand(*args))[0]
    return (pred - (target - MEAN) / 45).square().mean() + 0.35 * model.penalty


@t.no_grad()
def monitor(model, arrays):
    model.eval()
    errors = []
    for start in range(0, len(arrays[0]), 16):
        *args, target = (a[start:start + 16] for a in arrays)
        pred = model(*expand(*args))[0] * 45 + MEAN
        errors.append((pred - target).square().mean(1))
    model.train()
    return t.cat(errors).mean(0).sqrt().tolist()


def clipped_step(model, opt, buffers):
    opt.zero_grad(set_to_none=True)
    loss = loss_for(model, buffers)
    loss.backward()
    norm = t.nn.utils.clip_grad_norm_(model.parameters(), 3.)
    return loss.detach(), norm


def build_graph(model, opt, buffers):
    # The actual update is outside the graph, as in the original training loop.
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            clipped_step(model, opt, buffers)
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        values = clipped_step(model, opt, buffers)
    return graph, values


def member(backbone, variant, seed):
    return OUT / f"{backbone}_{variant}_{seed}"


def lock_file(path, definition):
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != definition:
            raise RuntimeError(f"Protocol/input drift in {path}")
    else:
        write(path, definition)


def train(backbone, variant, seed, steps, eager):
    folder = member(backbone, variant, seed)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    t.manual_seed(seed)
    t.cuda.reset_peak_memory_stats()
    model = make(backbone, variant).cuda()
    opt = t.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    tr, tr_hash = dataset("train", seed, "cuda", STEPS * BATCH)
    dev, dev_hash = dataset("monitor", 701, "cuda", 96)
    key = folder / "lock.json"
    definition = dict(source=signature(), training=tr_hash, monitoring=dev_hash,
                      backbone=backbone, variant=variant, seed=seed,
                      batch=BATCH, steps=STEPS, torch=str(t.__version__),
                      device=t.cuda.get_device_name(), eager=eager,
                      parameters=sum(p.numel() for p in model.parameters()))
    lock_file(key, definition)
    ckpt = folder / "last.pt"
    if (folder / "receipt.json").exists():
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf8"))
        if receipt["checkpoint"] != sha(ckpt) or receipt["lock"] != sha(key):
            raise RuntimeError(f"Changed checkpoint for {folder.name}")
        print("already complete", folder.name)
        return
    saved = 0
    curve = []
    if ckpt.exists():
        state = t.load(ckpt, weights_only=True, map_location="cpu")
        assert state["lock"] == sha(key)
        model.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        saved, curve = state["step"], state["curve"]
    if saved < steps:
        buffers = [a[:BATCH].clone() for a in tr]
        if not eager:
            graph, values = build_graph(model, opt, buffers)
        tick = time.monotonic()
        for i in range(saved, steps):
            for dst, a in zip(buffers, tr):
                dst.copy_(a[i * BATCH:(i + 1) * BATCH])
            opt.param_groups[0]["lr"] = (3e-4 * min((i + 1) / 250, 1.)
                * (0.05 + 0.475 * (1 + math.cos(math.pi * i / STEPS))))
            if eager:
                values = clipped_step(model, opt, buffers)
            else:
                graph.replay()
            if (i + 1) % 50 == 0 and not all(math.isfinite(float(v)) for v in values):
                raise FloatingPointError(f"nonfinite training loss/gradient at {i + 1}")
            opt.step()
            if (i + 1) % 500:
                continue
            scores = monitor(model, dev)
            if not np.isfinite(scores).all():
                raise FloatingPointError("invalid monitoring predictions")
            rec = dict(step=i + 1, rmse=scores, loss=float(values[0]),
                       grad_norm=float(values[1]), seconds=time.monotonic() - tick,
                       peak_allocated=t.cuda.max_memory_allocated())
            curve.append(rec)
            temp = ckpt.with_suffix(".tmp")
            t.save(dict(step=i+1, net=model.state_dict(), opt=opt.state_dict(),
                        curve=curve, lock=sha(key)), temp)
            temp.replace(ckpt)
            write(folder / "curve.json", curve)
            print(folder.name, rec, flush=True)
            hardware_guard()
            tick = time.monotonic()
    if steps == STEPS:
        assert curve[-1]["step"] == STEPS
        write(folder / "receipt.json", dict(
            backbone=backbone, variant=variant, seed=seed, updates=STEPS,
            lock=sha(key), checkpoint=sha(ckpt), train=tr_hash, dev=dev_hash,
            peak_allocated=max(r["peak_allocated"] for r in curve),
            measured_chunks_s=sum(r["seconds"] for r in curve),
            last_session_s=time.monotonic() - start,
            gate_norm=float(model.history_read.gate.detach().norm()),
            dev_rmse=curve[-1]["rmse"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    train_p = commands.add_parser("train")
    train_p.add_argument("--backbone", choices=BACKBONES, required=True)
    train_p.add_argument("--variant", choices=VARIANTS, required=True)
    train_p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train_p.add_argument("--steps", type=int, choices=(500, STEPS), default=STEPS)
    train_p.add_argument("--eager", action="store_true", help="disable CUDA graph")
    commands.add_parser("evaluate")
    opts = p.parse_args()
    t.set_num_threads(2)
    if opts.action == "train":
        train(opts.backbone, opts.variant, opts.seed, opts.steps, opts.eager)
    else:
        from planar_score import evaluate
        evaluate()


if __name__ == "__main__":
    main()
