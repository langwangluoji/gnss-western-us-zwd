"""Paired v3 full-budget training. Run only inside the isolated Slurm batch."""

import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from gnss_field.ground_field.model import gaussian_nll
from gnss_field.ground_field.sobolev import mean_objective
from gnss_field.ground_field.v3 import GraphDataset, StationGraphField, WINDOWS

ROOT = Path("artifacts/ground_field_v2")
OUT = Path("checkpoints")
STOP = False
ARMS = {
    "both": ("both", (168,), False, "equal"),
    "direct": ("direct", (168,), False, "equal"),
    "uniform": ("uniform", (168,), False, "equal"),
    "local": ("local", (168,), False, "equal"),
    "fixed": ("both", WINDOWS, False, "equal"),
    "time": ("both", WINDOWS, True, "equal"),
    "space": ("both", WINDOWS, False, "adaptive"),
    "joint": ("both", WINDOWS, True, "adaptive"),
    "tp": ("both", WINDOWS, True, "adaptive"),
}
PHASES = (("both", "direct"), ("uniform", "local"), ("fixed", "time"), ("space", "joint"), ("tp",))
LIMITS = {"mean": 40000, "physics": 4000, "scale": 2000, "factor": 2000}


def save(path, value):
    tmp = path.with_suffix(".partial")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def dataset(cfg, arm, device):
    split = cfg["split"]
    stats = cfg["normalization"]
    n = 3 if arm == "tp" else 1
    return GraphDataset(
        ROOT / "data_v1",
        split["fit"],
        stats["mean"][:n],
        stats["std"][:n],
        device,
        calibration=split["calibration"],
        paired_layout=True,
    )


def make_batch(ds, samples, i, stage, history):
    c = np.flatnonzero(samples["context"][i])
    q = samples["query"][i]
    role = "train"
    if stage in ("scale", "factor"):
        role = "calibration"
        rng = np.random.default_rng(80127 + i)
        q = rng.choice(ds.calibration, 64, replace=False)
    elif samples["hole_apply"][i]:
        xy = ds.geometry["train"][:, :2]
        centre = q[samples["hole_query"][i]]
        keep = np.linalg.norm(xy[c] - xy[centre], axis=1) >= 0.1
        if keep.any():
            c = c[keep]
    return ds.batch(int(samples["issues"][i]), c, q, role=role, history=history)


def objective(net, batch, stage):
    obs, req, y, m = batch
    p = net(obs, req)
    if stage in ("mean", "physics"):
        return mean_objective(p.mean, y, m, req.geometry, 0.25)
    if stage == "scale":
        sigma = (p.factor.square().sum(-1) + p.diagonal_std.square()).sqrt().view_as(y)
        return (sigma.log() + 0.5 * ((p.mean - y) / sigma).square())[m].mean()
    return gaussian_nll(
        p.mean.flatten(1), p.factor, p.diagonal_std, y.flatten(1), m.flatten(1), p.inverse
    )


@torch.no_grad()
def evaluate(net, ds, cfg, full=False, folder=None, prob=False):
    net.eval()
    origins = np.array(cfg["origins"])
    if not full:
        origins = origins[cfg["monitor_indices"]]
    query = np.arange(len(ds.geometry["dev"]))
    layouts = cfg["split"]["layouts"]
    reports, errors = {}, []
    for name, c in layouts.items():
        if not full and not name.endswith("_0.2"):
            continue
        rows = []
        pair_totals = np.zeros(4)
        if prob:
            geo = ds.geometry["dev"][:, :2]
            i, j = np.triu_indices(len(geo), 1)
            distance = np.linalg.norm(geo[i] - geo[j], axis=1)
            keep = (distance > 0) & (distance < 0.05)
            i, j = i[keep], j[keep]
        for issue in origins:
            obs, r, y, m = ds.batch(int(issue), c, query, "dev", max(net.windows))
            p = net(obs, r)
            e = (p.mean - y) * float(ds.std[0])
            if not torch.isfinite(e).all():
                raise FloatingPointError("Nonfinite evaluation")
            rows.append(e.masked_fill(~m, float("nan"))[0].cpu().numpy())
            if prob:
                f = p.factor[0].reshape(len(query), 7, -1)
                d = p.diagonal_std[0].reshape(len(query), 7)
                ok = m[0, :, [0, 6]].all(-1)
                valid = ok[i] & ok[j]
                residual = e[0, :, 6] - e[0, :, 0]
                err = (residual[i] - residual[j])[valid]
                u = f[:, 6] - f[:, 0]
                diag = d[:, 6].square() + d[:, 0].square()
                marginal = diag + f[:, 6].square().sum(-1) + f[:, 0].square().sum(-1)
                vars_ = [marginal[i] + marginal[j], diag[i] + diag[j] + (u[i] - u[j]).square().sum(-1)]
                for k, var in enumerate(vars_):
                    sd = var[valid].sqrt() * float(ds.std[0])
                    z = err / sd
                    crps = sd * (
                        z * torch.erf(z / math.sqrt(2))
                        + math.sqrt(2 / math.pi) * torch.exp(-z * z / 2)
                        - 1 / math.sqrt(math.pi)
                    )
                    pair_totals[k] += crps.sum().item()
                pair_totals[2] += len(err)
                pair_totals[3] += int((err.abs() <= 1.644854 * sd).sum())
        arr = np.stack(rows)
        n = np.isfinite(arr).sum(0)
        macro = np.sqrt(np.nansum(arr.astype(float) ** 2, axis=0) / np.maximum(n, 1))
        curve = [float(macro[n[:, h] > 0, h].mean()) for h in range(7)]
        reports[name] = dict(rmse=curve, stations=(n > 0).sum(0).tolist())
        if prob:
            a, b, count, cov = pair_totals
            reports[name].update(
                pair_count=int(count),
                independent_crps=a / count,
                joint_crps=b / count,
                coverage90=cov / count,
            )
        if full:
            errors.append(arr)
    if full:
        np.savez_compressed(
            folder / "errors.npz", errors=np.stack(errors), origins=origins, layouts=list(reports)
        )
    score = float(
        np.mean([r["rmse"][h] for key, r in reports.items() if key.endswith("_0.2") for h in (0, 6)])
    )
    return dict(score=score, by_layout=reports)


def stop_request(*_):
    global STOP
    STOP = True


def fit(cfg, seed, arm, samples, stage="mean", physics="off", parent=None, *, test=False):
    torch.manual_seed(seed)
    graph, windows, adaptive, spatial = ARMS[arm]
    ds = dataset(cfg, arm, "cuda" if torch.cuda.is_available() else "cpu")
    net = StationGraphField(
        ds.mean,
        ds.std,
        windows=windows,
        graph=graph,
        adaptive_time=adaptive,
        spatial=spatial,
        physics=physics,
    ).to(ds.device)
    folder = OUT / f"{arm}_{physics}_{stage}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    last, best, done = (folder / p for p in ("last.pt", "best.pt", "done.json"))
    if done.exists():
        if not best.exists():
            raise RuntimeError("Missing best")
        return best
    if parent:
        net.load_state_dict(load(parent))
    net.set_stage(stage)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.01)
    maximum = 2 if test else LIMITS[stage]
    step = stale = 0
    minimum = reference = math.inf
    if last.exists():
        state = load(last)
        if state["contract"] != cfg["contract"] or state["maximum"] != maximum:
            raise RuntimeError("Changed training contract")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, stale, minimum, reference = state["selection"]

    def checkpoint():
        save(
            last,
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                selection=(step, stale, minimum, reference),
                maximum=maximum,
                contract=cfg["contract"],
            ),
        )

    start = time.monotonic()
    initial = step
    print(folder, "starting", step, flush=True)
    while step < maximum and not (stage == "mean" and step >= 20000 and stale >= 4):
        net.train()
        lr = (
            0.0003
            * min((step + 1) / (500 if stage == "mean" else 100), 1)
            * (0.05 + 0.475 * (1 + math.cos(math.pi * step / maximum)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        for micro in range(2):
            i = step * 2 + micro
            batch = make_batch(ds, samples, i, stage, max(windows))
            if not batch[3].any():
                continue
            loss = objective(net, batch, stage)
            (loss / 2).backward()
            losses.append(loss.detach())
        if losses:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        step += 1
        if step in (1, 10, 50) or step % 100 == 0:
            print(
                folder,
                step,
                "lr",
                lr,
                "loss",
                float(torch.stack(losses).mean()) if losses else None,
                "seconds/update",
                (time.monotonic() - start) / (step - initial),
                flush=True,
            )
        validation = stage in ("mean", "physics") and (step % 1000 == 0 or step == maximum)
        if validation:
            report = evaluate(net, ds, cfg)
            score = report["score"]
            if not math.isfinite(score):
                raise FloatingPointError("Validation")
            save(folder / f"val_{step}.json", report)
            if score < minimum:
                minimum = score
                save(best, net.state_dict())
            if step >= 20000:
                if score < reference - 0.03:
                    reference, stale = score, 0
                else:
                    stale += 1
            print(folder, step, "validation", score, "stale", stale, flush=True)
        if step % 500 == 0 or step == maximum or STOP or validation:
            checkpoint()
        if STOP:
            raise SystemExit(75)
    if stage in ("scale", "factor"):
        save(best, net.state_dict())
    net.load_state_dict(load(best))
    report = {} if stage == "scale" else evaluate(net, ds, cfg, True, folder, stage == "factor")
    save(done, dict(step=step, stage=stage, seed=seed, arm=arm, physics=physics, **report))
    print(folder, "completed", step, report.get("score"), flush=True)
    return best


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    signal.signal(signal.SIGUSR1, stop_request)
    cfg = json.loads(Path("contract.json").read_text())
    phase, seed = map(int, sys.argv[1:])
    if seed not in (17, 42) or phase not in range(6):
        raise ValueError("Unknown job")
    with np.load(f"samples_{seed}.npz") as f:
        samples = dict(f)
    if phase < 5:
        for arm in PHASES[phase]:
            fit(cfg, seed, arm, samples)
        if phase != 4:
            return
    arm = "joint" if phase == 5 else "tp"
    parent = OUT / f"{arm}_off_mean_{seed}/best.pt"
    for mode in ("free", "fixed", "dynamic"):
        fit(cfg, seed, arm, samples, "physics", mode, parent)
    # Probability reference uses the uncorrected arm, no development-based switching.
    scale = fit(cfg, seed, arm, samples, "scale", "off", parent)
    fit(cfg, seed, arm, samples, "factor", "off", scale)


if __name__ == "__main__":
    main()
