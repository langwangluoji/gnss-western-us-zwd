"""Independent overnight comparison. Reuse P6 samples and evaluation."""

import math, time, sys, json, hashlib, subprocess
from pathlib import Path
import torch as t
import numpy as np

parent = Path(__file__).resolve().parent.parent / "20261215_v37_dynamics"
sys.path.append(str(parent))
from run import (
    schedule,
    batch,
    base,
    orig,
    layouts,
    here,
    evaluate,
    Field,
    objective,
    root,
)

p8 = parent.parent / "20261216_v38_scale"
sys.path.append(str(p8))
from dynamics import Process, risk
from probscore import assess
import csv
from score import macro

out = root / "p10_process"
out.mkdir(exist_ok=True)
arms = ["diag", "joint", "temporal"]


def choose():
    # Shorten only for consistent gains over 168 h in both seeds.
    f = Path(__file__).with_name("scores.csv")
    with f.open() as src:
        table = {
            (r["model"], r["seed"]): r
            for r in csv.DictReader(src)
            if r["density"] == "20"
        }

    def score(a, s, k):
        return float(table[a, s][k])

    selected = "h168"
    for a in ["h1", "h3", "h6", "h24", "h72", "currentnet", "adaptive"]:
        if all(
            score(a, s, k) < score(selected, s, k)
            for k in ["h0", "mean1_6"]
            for s in ["17", "42"]
        ):
            selected = a
    return selected


def train(seed, arm, plan, probe=False):
    t.manual_seed(seed)
    variant = "h168" if probe else choose()
    print("input", variant, flush=True)
    net = Process(variant, arm).cuda()
    opt = t.optim.AdamW(net.parameters(), fused=True)
    folder = out / f"{arm}_{seed}"
    sig = hashlib.sha256(
        b"".join(
            f.read_bytes()
            for f in [
                parent / "model.py",
                parent / "run.py",
                Path(__file__),
                p8 / "scale.py",
                Path(__file__).with_name("history.py"),
                Path(__file__).with_name("dynamics.py"),
                Path(__file__).with_name("probscore.py"),
                parent / "score.py",
            ]
        )
    ).hexdigest()
    start, best, wait = 0, 1e9, 0
    if not probe:
        folder.mkdir(exist_ok=True)
        if (folder / "last.pt").exists():
            a = t.load(folder / "last.pt", map_location="cpu", weights_only=True)
            assert a["sig"] == sig and a["variant"] == variant
            net.load_state_dict(a["net"])
            opt.load_state_dict(a["opt"])
            start, best, wait = a["step"], a["best"], a["wait"]
    cur = [a[0].clone() for a in plan]

    def fb():
        opt.zero_grad(set_to_none=True)
        args, y = batch(*cur)
        pred, r, params = net(*args)
        mode = {"balance": "physical", "damp": "smooth"}.get(arm, arm)
        loss = (
            sum(
                objective(
                    pred[i : i + 1],
                    r[i : i + 1],
                    y[i : i + 1],
                    args[2][i : i + 1],
                    mode,
                )
                for i in range(2)
            )
            * 0.5
        )
        loss = loss + 0.035 * risk(pred, params, y, args[2])
        loss.backward()
        return loss.detach(), t.nn.utils.clip_grad_norm_(net.parameters(), 3)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(4):
            fb()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss, norm = fb()
    tick = time.monotonic()
    n = len(plan[0])
    for j in range(start, n):
        if wait >= 4:
            break
        for dst, src in zip(cur, plan):
            dst.copy_(src[j])
        opt.param_groups[0]["lr"] = (
            0.0003
            * min((j + 1) / 500, 1)
            * (0.05 + 0.475 * (1 + math.cos(math.pi * j / 40000)))
        )
        graph.replay()
        opt.step()
        step = j + 1
        if step % 100 == 0:
            assert np.isfinite(float(loss) + float(norm))
        if step % 1000 and step < n:
            continue
        score = macro(evaluate(net))[[0, 6]]
        key = float(score.mean())
        assert np.isfinite(key)
        print(
            time.ctime(),
            arm,
            seed,
            step,
            float(loss),
            score,
            round(time.monotonic() - tick, 2),
            flush=True,
        )
        if probe:
            return
        if key < best - 0.03:
            best, wait = key, 0
            t.save(net.state_dict(), folder / "tmp.pt")
            (folder / "tmp.pt").replace(folder / "best.pt")
        elif step >= 20000:
            wait += 1
        t.save(
            dict(
                sig=sig,
                variant=variant,
                net=net.state_dict(),
                opt=opt.state_dict(),
                step=step,
                best=best,
                wait=wait,
            ),
            folder / "tmp.pt",
        )
        (folder / "tmp.pt").replace(folder / "last.pt")
        with (folder / "log.jsonl").open("a") as f:
            print(
                json.dumps(dict(step=step, score=score.tolist(), best=best, wait=wait)),
                file=f,
            )
        while (
            int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ]
                ).splitlines()[0]
            )
            >= 85
        ):
            time.sleep(45)
        tick = time.monotonic()
    net.load_state_dict(t.load(folder / "best.pt", weights_only=True))
    ref = np.load(base / f"checkpoints/joint_off_mean_{seed}/errors.npz")
    assert np.array_equal(orig, ref["origins"]) and np.array_equal(
        layouts, ref["layouts"]
    )
    for mode in [""]:
        file = folder / ((mode or "errors") + ".npz")
        if file.exists():
            continue
        e = assess(net, folder)
        assert np.array_equal(np.isfinite(e), np.isfinite(ref["errors"]))
        print(arm, seed, mode, macro(e[1::3]), flush=True)
        np.savez(folder / "tmp.npz", errors=e, origins=orig, layouts=layouts)
        (folder / "tmp.npz").replace(file)
    (folder / "done").write_text(sig)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        train(17, "joint", schedule(17, 200), True)
    elif sys.argv[1] == "run":
        assert len(list((root / "p9_history").glob("*/done"))) == 14
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("compare.py"))], check=True
        )
        plans = {}
        for arm in arms:
            for seed in (17, 42):
                if (out / f"{arm}_{seed}" / "done").exists():
                    continue
                if seed not in plans:
                    plans[seed] = schedule(seed, 40000)
                train(seed, arm, plans[seed])
                t.cuda.empty_cache()
                subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("summary.py"))],
                    check=True,
                )
