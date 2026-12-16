from pathlib import Path
import csv, json, hashlib, sys, time, subprocess
import numpy as np
import torch as t
from model import Field, objective

here = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
out = root / "p6_dynamics"
out.mkdir(exist_ok=True)
base = root / "tongji_v3/formal_01"
data = root / "data_v1"
cfg = json.loads((base / "contract.json").read_bytes())
sp = cfg["split"]
hours = np.load(data / "hours.npy")
assert np.all(np.diff(hours) == 1) and hours[-1] < 438288
geom = np.load(data / "geometry.npz")
groups = geom["train_groups"]
with open(data / "split.csv", encoding="utf-8-sig") as f:
    site = {r["station"]: int(r["physical_group"]) for r in csv.DictReader(f)}
assert not set(groups[sp["fit"]]) & {site[i] for i in geom["dev_ids"]}
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32 = True
gpu = lambda x: t.as_tensor(x, device="cuda")
z, gd = [
    gpu(np.load(data / (k + ".npy"), mmap_mode="r")[:, :, 0].copy()).float()
    for k in ("train", "dev")
]
g, d = [gpu(geom[k]).float() for k in ("train", "dev")]
past = gpu(np.arange(-167, 1))
future = gpu(np.arange(7))
orig = np.array(cfg["origins"])
layouts = list(sp["layouts"])
assert orig.min() >= 429528 and orig.max() + 6 <= hours[-1]


def schedule(seed, n):
    a = np.load(root / f"refinement_v4_backbone/samples_{seed}.npz")
    ctx, q, issue, hole, hq = [
        a[k][: 2 * n]
        for k in ("context", "query", "issues", "hole_apply", "hole_query")
    ]
    assert len(q) == 2 * n and issue.min() >= hours[167] and issue.max() + 6 < 429528
    assert np.isin(q, sp["fit"]).all() and np.isin(ctx.nonzero()[1], sp["fit"]).all()
    xy = geom["train"][:, :2]
    c = np.zeros((2 * n, 365), np.int32)
    mask = np.zeros_like(c, bool)
    for i, row in enumerate(ctx):
        ids = np.flatnonzero(row)
        if hole[i]:
            keep = np.linalg.norm(xy[ids] - xy[q[i, hq[i]]], axis=1) >= 0.1
            if keep.any():
                ids = ids[keep]
        c[i, : len(ids)] = ids
        mask[i, : len(ids)] = True
    for i in range(0, len(c), 256):
        sl = slice(i, i + 256)
        assert not (
            (groups[c[sl, :, None]] == groups[q[sl, None, :]]) & mask[sl, :, None]
        ).any()
    return [gpu(x.reshape(n, 2, *x.shape[1:])) for x in (c, mask, q, issue)]


def batch(c, m, q, i):
    pos = i[:, None, None] - int(hours[0])
    x = z[pos + past, c[:, :, None]]
    y = z[pos + future, q[:, :, None]]
    return (x, g[c], g[q], m, i), (y - 80) / 45


@t.no_grad()
def evaluate(net, full=False, mode=""):
    errs = []
    for name in layouts:
        if not full and not name.endswith("0.2"):
            continue
        ids = gpu(sp["layouts"][name])
        assert np.isin(sp["layouts"][name], sp["fit"]).all()
        ii = gpu(orig if full else orig[cfg["monitor_indices"]])
        rows = []
        for h in ii.split(6):
            pos = h[:, None, None] - int(hours[0])
            x = z[pos + past, ids[:, None]]
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            p = net(
                x,
                g[ids].expand(len(h), -1, -1),
                d.expand(len(h), -1, -1),
                t.ones_like(x[:, :, 0], dtype=t.bool),
                h,
                mode,
            )[0]
            rows.append(p * 45 + 80 - y)
        errs.append(t.cat(rows))
    e = t.stack(errs).cpu().numpy()
    assert np.isfinite(e).any()
    return e


def metrics(e):
    rm = lambda a: float(np.sqrt(np.nanmean(a.astype("f8") ** 2)))
    return [rm(e[..., 0]), rm(e[..., 1:]), rm(e[..., 6]), rm(e[..., 6] - e[..., 0])]


def train(seed, arm, plan, probe=False):
    t.manual_seed(seed)
    net = Field(arm).cuda()
    opt = t.optim.AdamW(net.parameters(), lr=0.001, fused=True)
    n = len(plan[0])
    path = out / f"{arm}_{seed}"
    if not probe:
        path.mkdir(exist_ok=True)
    sig = hashlib.sha256(
        (here / "model.py").read_bytes() + Path(__file__).read_bytes()
    ).hexdigest()
    start, best, wait = 0, 1e9, 0
    if not probe and (path / "last.pt").exists():
        state = t.load(path / "last.pt", map_location="cpu", weights_only=True)
        assert state["sig"] == sig
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start, best, wait = state["step"], state["best"], state["wait"]
    cur = [a[0].clone() for a in plan]

    def fb():
        opt.zero_grad(set_to_none=True)
        args, y = batch(*cur)
        p, r, v = net(*args)
        loss = objective(p, r, y, args[2], arm)
        loss.backward()
        norm = t.nn.utils.clip_grad_norm_(net.parameters(), 3)
        return loss, norm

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
    for j in range(start, n):
        if wait >= 4:
            break
        for dst, src in zip(cur, plan):
            dst.copy_(src[j])
        graph.replay()
        opt.step()
        step = j + 1
        if step % 1000 == 0 and not probe:
            temp = lambda: int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ]
                ).splitlines()[0]
            )
            if temp() >= 85:
                while temp() > 75:
                    time.sleep(30)
        if step % 100 == 0:
            assert np.isfinite(float(loss.detach())) and np.isfinite(float(norm))
        if step % 1000 and step != n:
            continue
        t.cuda.synchronize()
        elapsed = time.monotonic() - tick
        print(
            time.strftime("%F %T") if sys.platform != "win32" else time.ctime(),
            arm,
            seed,
            step,
            float(loss.detach()),
            float(norm),
            round(elapsed, 2),
            flush=True,
        )
        score = metrics(evaluate(net))
        print("monitor", score, flush=True)
        if probe:
            print("peak MB", t.cuda.max_memory_allocated() / 1e6)
            return
        key = (score[0] + score[2]) / 2
        assert np.isfinite(key)
        if key < best - 0.03:
            best, wait = key, 0
            t.save(net.state_dict(), path / "tmp.pt")
            (path / "tmp.pt").replace(path / "best.pt")
        elif step >= 20000:
            wait += 1
        t.save(
            dict(
                sig=sig,
                step=step,
                net=net.state_dict(),
                opt=opt.state_dict(),
                best=best,
                wait=wait,
            ),
            path / "tmp.pt",
        )
        (path / "tmp.pt").replace(path / "last.pt")
        with (path / "log.jsonl").open("a") as f:
            print(
                json.dumps(dict(step=step, monitor=score, best=best, wait=wait)), file=f
            )
        tick = time.monotonic()
    net.load_state_dict(t.load(path / "best.pt", weights_only=True))
    ref = np.load(base / f"checkpoints/joint_off_mean_{seed}/errors.npz")
    assert np.array_equal(ref["origins"], orig) and np.array_equal(
        ref["layouts"], layouts
    )
    for mode in (
        [""]
        + (["shuffle"] if arm != "late" else [])
        + (["still", "flip", "rotate"] if net.flow else [])
    ):
        file = path / ((mode or "errors") + ".npz")
        if file.exists():
            continue
        e = evaluate(net, True, mode)
        assert np.array_equal(np.isfinite(e), np.isfinite(ref["errors"]))
        print(arm, seed, mode, metrics(e[1::3]), flush=True)
        np.savez(path / "tmp.npz", errors=e, origins=orig, layouts=layouts)
        (path / "tmp.npz").replace(file)
    (path / "done").write_text(sig)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        train(17, "physical", schedule(17, 200), True)
    else:
        plans = {}
        for arm in ["lstm", "flow", "late", "physical", "smooth", "gru"]:
            for seed in [17, 42]:
                if (out / f"{arm}_{seed}" / "done").exists():
                    continue
                if seed not in plans:
                    plans[seed] = schedule(seed, 40000)
                train(seed, arm, plans[seed])
                t.cuda.empty_cache()
                if (here / "score.py").exists():
                    subprocess.run(
                        [sys.executable, str(here / "score.py")], check=False
                    )
