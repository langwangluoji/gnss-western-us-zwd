"""Serial paired fits. Keep pilot checkpoints separate from the final evaluation."""
import argparse
import shutil
import time

from replay import (HERE, PARENT, DEST, OLD, Experiment, SEEDS, N, inputs, read,
                    plan_hash, write, sha, np, t, tr, j, json)
from direction import Direction, ARMS, core_sha256


def safety(model, tag):
    args, y = j.obs.batch(*(a[0] for a in tr.schedule(17, 2)))
    assert not args[-1].isfinite().any()
    t.manual_seed(17)
    ref = Experiment("111").cuda()
    t.manual_seed(17)
    net = model(tag).cuda()
    state = net.state_dict()
    for k, v in ref.state_dict().items():
        t.testing.assert_close(state[k], v, atol=0, rtol=0)
    with t.no_grad():
        origin = ref(*args)
    out = net(*args)
    pred, level, par = out
    if tag != "fixed_bearing":
        t.testing.assert_close(out, origin, atol=0, rtol=0)
    loss = sum(tr.objective(pred[i:i+1], level[i:i+1], y[i:i+1], args[2][i:i+1], tag)
               for i in range(2)) / 2 + 0.035 * tr.composite(pred, par, y, args[2]) + 0.35 * net.penalty
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    extra = [p for k, p in net.named_parameters() if k not in ref.state_dict()]
    grad = sum(float(p.grad.abs().sum()) for p in extra if p.grad is not None)
    assert not extra or grad > 0
    with t.no_grad():
        dirty = args[0].masked_fill(~args[3].unsqueeze(-1), 450.)
        t.testing.assert_close(net(dirty, *args[1:-1], t.randn_like(args[-1])), out, atol=0, rtol=0)
    return dict(parameters=sum(p.numel() for p in net.parameters()), extra=sum(p.numel() for p in extra),
                extra_grad_l1=grad, init_max_mm=float((pred.detach() - origin[0]).abs().max() * 45))


def lock_inputs(name, files, tags, model):
    replay = read(DEST / "replay.json")
    assert replay["inputs"] == inputs() and replay["script"] == sha(HERE / "replay.py")
    assert replay["torch"] == str(t.__version__) and replay["gpu"] == t.cuda.get_device_name()
    assert [c["seed"] for c in replay["controls"] if c["exact"]] == SEEDS
    sources = {file: sha(HERE / file) for file in files}
    sources.update(export=core_sha256, portable=sha(PARENT / "portable.py"),
                   replay=sha(DEST / "replay.json"))
    path = DEST / f"lock_{name}.json"
    checks = {tag: safety(model, tag) for tag in tags}
    print("CUDA", checks, flush=True)
    if path.exists():
        prior = read(path)
        assert prior["sources"] == sources and list(prior["checks"]) == list(tags)
    else:
        write(path, dict(sources=sources, checks=checks, seeds=SEEDS, updates=N))
    return sha(path), {c["seed"]: c["schedule"] for c in replay["controls"]}


def curve(folder):
    return [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]


def run_one(root, tag, seed, plan, lock):
    folder = root / f"{tag}_{seed}"
    receipt = folder / "receipt.json"
    steps = len(plan[0])
    if receipt.exists():
        rec = read(receipt)
        assert rec["steps"] == steps and rec["lock"] == lock
        for k, file in (("weights", "final.pt"), ("dev", "errors.npz"), ("curve", "log.jsonl")):
            assert rec[k] == sha(folder / file)
        return rec
    tr.out = root
    t.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if not (folder / "done").exists():
        tr.train(seed, tag, plan)
    log = curve(folder)
    assert log[-1]["step"] == steps and np.isfinite(log[-1]["score"]).all()
    state = t.load(folder / "last.pt", map_location="cpu", weights_only=True)
    assert state["step"] == steps
    for key, value in t.load(folder / "final.pt", map_location="cpu", weights_only=True).items():
        assert t.equal(value, state["net"][key])
    with np.load(folder / "errors.npz") as z, np.load(OLD / f"111_{seed}/errors.npz") as ref:
        assert np.array_equal(np.isfinite(z["errors"]), np.isfinite(ref["errors"]))
        assert all(np.array_equal(z[k], ref[k]) for k in ("origins", "layouts"))
    rec = dict(arm=tag, seed=seed, steps=steps, lock=lock, last_session_s=time.monotonic()-start,
               peak_allocated=t.cuda.max_memory_allocated(), monitor=log[-1]["score"],
               weights=sha(folder / "final.pt"), dev=sha(folder / "errors.npz"),
               curve=sha(folder / "log.jsonl"))
    write(receipt, rec)
    print(rec, flush=True)
    t.cuda.empty_cache()
    return rec


def run(name, files, tags, model, pilot_only):
    lock, schedules = lock_inputs(name, files, tags, model)
    tr.Memory = model
    pilot = DEST / "pilot"
    pilot.mkdir(exist_ok=True)
    plans = {s: tr.schedule(s, N) for s in SEEDS}
    assert {s: plan_hash(v) for s, v in plans.items()} == schedules
    reference = curve(OLD / "111_17")[0]
    assert reference["step"] == 1000
    passed = []
    for tag in tags:
        rec = run_one(pilot, tag, 17, [x[:1000] for x in plans[17]], lock)
        delta = np.subtract(rec["monitor"], reference["score"])
        if delta.max() <= 1.0:
            passed.append(tag)
        print("screen", tag, delta, "passed", tag in passed, flush=True)
    if pilot_only:
        return
    for tag in passed:
        for seed in SEEDS:
            if seed == 17:
                folder = DEST / f"{tag}_17"
                folder.mkdir(exist_ok=True)
                if not (folder / "last.pt").exists():
                    # Copy no pilot scores, done marker or forecasts into the full run.
                    for file in ("log.jsonl", "last.pt"):
                        shutil.copyfile(pilot / folder.name / file, folder / file)
            run_one(DEST, tag, seed, plans[seed], lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-only", action="store_true")
    run("A", ["fit.py", "direction.py", "design.json", "test_direction.py"], ARMS,
        Direction, parser.parse_args().pilot_only)
