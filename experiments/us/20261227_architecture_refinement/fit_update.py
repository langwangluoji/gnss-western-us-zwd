"""C: paired hourly update task. Only the last six of seven targets are updated."""
import math
import subprocess
import time

from replay import (DEST, OLD, HERE, SEEDS, N, inputs, read, write, plan_hash, sha,
                    tr, j, np, t, hours, orig, sp)
from run import cfg, g, d, z, gd, gpu
from gain import Increment, objective
from domain import dump


def batch(c, m, q, issue):
    pos = issue[:, None, None] - int(hours[0])
    x = j.obs.read_history(pos, c[:, :, None])
    y = z[pos - 1 + j.obs.future, q[:, :, None]]
    return (x, g[c], g[q], m, issue), (y - 80) / 45


@t.no_grad()
def monitor(net):
    values = []
    for name in tr.layouts:
        if not name.endswith("_0.2"):
            continue
        ids = gpu(sp["layouts"][name])
        rows = []
        for h in gpu(orig[cfg["monitor_indices"]]).split(6):
            pos = h[:, None, None] - int(hours[0])
            x = j.obs.read_history(pos, ids[:, None])
            pred = net(x, g[ids].expand(len(h), -1, -1), d.expand(len(h), -1, -1),
                       t.ones_like(x[..., 0], dtype=t.bool), h)[1]
            y = gd[pos + j.obs.future[:6]].transpose(1, 3).squeeze(3)
            rows.append(45 * pred + 80 - y)
        values.append(t.cat(rows))
    return tr.macro(t.stack(values).cpu().numpy())[[0, 5]].tolist()


def fit(seed, lock, expected, reference):
    folder = DEST / f"increment_{seed}"
    folder.mkdir(exist_ok=True)
    rec = folder / "receipt.json"
    last = folder / "last.pt"
    if rec.exists():
        saved = read(rec)
        assert saved["lock"] == lock and saved["steps"] == N
        assert sha(folder / "final.pt") == saved["weights"]
        return saved
    plan = tr.schedule(seed, N)
    assert plan_hash(plan) == expected
    assert plan[3].min().item() - 1 >= hours[0] and plan[3].max().item() + 5 < 429528
    cur = [x[0].clone() for x in plan]
    args, y = batch(*cur)
    old, original_y = j.obs.batch(*cur)
    t.testing.assert_close(old[:5], args, equal_nan=True, atol=0, rtol=0)
    t.testing.assert_close(y[..., 1:], original_y[..., :6], equal_nan=True, atol=0, rtol=0)
    t.manual_seed(seed)
    net = Increment().cuda()
    opt = t.optim.AdamW(net.parameters(), fused=True)
    history = []
    if last.exists():
        state = t.load(last, map_location="cpu", weights_only=True)
        assert state["lock"] == lock and state["seed"] == seed
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        history = state["history"]
        if seed == 17 and history[0]["score"][0] > reference + 2:
            raise ValueError("Pilot stopped")
    start = history[-1]["step"] if history else 0

    def backward():
        opt.zero_grad(set_to_none=True)
        args, target = batch(*cur)
        loss = objective(net(*args), target, args[2])
        loss.backward()
        return loss.detach(), t.nn.utils.clip_grad_norm_(net.parameters(), 3.)

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(4):
            backward()
    t.cuda.current_stream().wait_stream(stream)
    for module in (net.long.qkv, net.local_gain[-1], net.prior_head[-1][-1]):
        assert module.weight.grad.isfinite().all() and module.weight.grad.abs().sum() > 0
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        loss, norm = backward()
    tic = time.monotonic()
    for i in range(start, N):
        for dst, src in zip(cur, plan):
            dst.copy_(src[i])
        opt.param_groups[0]["lr"] = (.0003 * min((i+1) / 500, 1)
                                     * (.05 + .475 * (1 + math.cos(math.pi*i/40000))))
        graph.replay()
        opt.step()
        if (i+1) % 100 == 0:
            assert np.isfinite(float(loss) + float(norm))
        if (i+1) % 1000:
            continue
        score = monitor(net)
        assert np.isfinite(score).all()
        row = dict(step=i+1, loss=float(loss), score=score, seconds=time.monotonic()-tic)
        history.append(row)
        print("increment", seed, row, flush=True)
        t.save(dict(net=net.state_dict(), opt=opt.state_dict(), seed=seed, history=history,
                    lock=lock), folder / "tmp.pt")
        (folder / "tmp.pt").replace(last)
        write(folder / "curve.json", history)
        if i == 999 and seed == 17:
            print("pilot 0 h minus 111", score[0]-reference, flush=True)
            if score[0] > reference + 2:
                raise ValueError("Pilot stopped")
        while int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits"]).splitlines()[0]) >= 85:
            time.sleep(45)
        tic = time.monotonic()
    assert [r["step"] for r in history] == list(range(1000, N+1, 1000))
    t.save(net.state_dict(), folder / "tmp.pt")
    (folder / "tmp.pt").replace(folder / "final.pt")
    record = dict(seed=seed, steps=N, lock=lock, weights=sha(folder / "final.pt"),
                  parameters=sum(v.numel() for v in net.parameters()),
                  monitor_0_5=history[-1]["score"], pilot_0_5=history[0]["score"],
                  seconds=sum(r["seconds"] for r in history), reference_0_seed17=reference)
    write(rec, record)
    return record


if __name__ == "__main__":
    from fit import curve
    from direction import collect
    import hashlib
    replay = read(DEST / "replay.json")
    assert inputs() == replay["inputs"] and sha(HERE / "replay.py") == replay["script"]
    assert replay["torch"] == str(t.__version__) and replay["gpu"] == t.cuda.get_device_name()
    controls = {c["seed"]: c["schedule"] for c in replay["controls"] if c["exact"]}
    files = ["design.json", "update_plan.json", "gain.py", "fit_update.py", "reuse.py",
             "direction.py", "test_gain.py", "score_update.py", "cost_update.py"]
    lockfile = DEST / "lock_C.json"
    dump(lockfile, dict(code={f: sha(HERE / f) for f in files},
                        core=hashlib.sha256(collect()).hexdigest(), replay=sha(DEST / "replay.json")))
    records = []
    ref = curve(OLD / "111_17")[0]["score"][0]
    for s in SEEDS:
        records.append(fit(s, sha(lockfile), controls[s], ref))
        t.cuda.empty_cache()
    dump(HERE / "results_C" / "training.json", dict(lock=read(lockfile), members=records))
