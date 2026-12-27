"""Serial exact-budget fits. Start in the repository root."""
import argparse
import hashlib
import shutil
import torch as t
import numpy as np
from background_models import (ARMS, ARCH, PREVIOUS, HERE, WORK, Calendar, calendar_data,
                               make, residual_batch, read, digest, dump, core_sha256)
from fit import run_one, curve
from replay import Experiment, tr, j, OLD, SEEDS, N, plan_hash, inputs


def batch_residual(*draw):
    return residual_batch(*j.obs.batch(*draw), calendar)


def check(tag, cal, plan):
    draw = [row[0] for row in plan]
    args, y = j.obs.batch(*draw)
    assert not args[-1].isfinite().any()
    t.manual_seed(17)
    ref = Experiment("111").cuda()
    t.manual_seed(17)
    net = make(tag, cal).cuda()
    state = net.state_dict()
    for k, v in ref.state_dict().items():
        t.testing.assert_close(state[k], v, atol=0, rtol=0)
    with t.no_grad():
        control = ref(*args)
        expected = net(*args)
        dirty = args[0].masked_fill(~args[3].unsqueeze(-1), 700.)
        t.testing.assert_close(net(dirty,*args[1:-1],t.randn_like(args[-1])), expected, atol=0, rtol=0)
    if tag == "feature":
        t.testing.assert_close(expected, control, atol=0, rtol=0)
        train_args, target = args, y
    else:
        train_args, target = residual_batch(args, y, cal)
    pred, level, par = net(*train_args)
    t.testing.assert_close(pred-target, expected[0]-y, equal_nan=True, atol=1e-6, rtol=1e-6)
    t.testing.assert_close(par, expected[2], atol=0, rtol=0)
    def loss(p, l, z):
        point = sum(tr.objective(p[i:i+1], l[i:i+1], z[i:i+1], args[2][i:i+1], tag)
                    for i in range(2)) / 2
        return point + .035 * tr.composite(p, par, z, args[2]) + .35 * net.penalty
    total = loss(pred,level,target)
    with t.no_grad():
        other = loss(expected[0], expected[1], y)
        t.testing.assert_close(total, other, atol=1e-6, rtol=1e-6)
    total.backward()
    assert t.isfinite(total)
    grads = {k:float(v.grad.abs().sum()) for k,v in net.named_parameters() if v.grad is not None}
    assert all(np.isfinite(list(grads.values()))) and grads["height.0.weight"]>0
    extra = {k:v for k,v in grads.items() if k not in ref.state_dict()}
    assert len(extra)==(6 if tag=="feature" else 0) and all(v>0 for v in extra.values())
    return dict(parameters=sum(p.numel() for p in net.parameters()), extra_grads=extra,
                height_grad=grads["height.0.weight"], loss=float(total.detach()),
                loss_restore_abs=float((total.detach()-other).abs()),
                initial_change_mm=float((expected[0]-control[0]).abs().max()*45))


def fit(tag, root, seed, plan, key):
    tr.batch = batch_residual if tag == "residual" else j.obs.batch
    return run_one(root,tag,seed,plan,key)


def main(only):
    global calendar
    history = read(ARCH / "replay.json")
    assert inputs() == history["inputs"] and history["script"] == digest(ARCH / "replay.py")
    assert history["gpu"] == t.cuda.get_device_name() and history["torch"] == str(t.__version__)
    raw = calendar_data()
    calendar = Calendar(*raw,"cuda")
    plans = {s: tr.schedule(s,N) for s in SEEDS}
    schedule = {str(s):plan_hash(p) for s,p in plans.items()}
    assert schedule == read(PREVIOUS / "lock.json")["schedule"]
    for s,plan in plans.items():
        assert plan[3].min() >= 403224 + 167 and plan[3].max() + 6 < 429528
        old = OLD / f"111_{s}"
        prev = next(row for row in history["controls"] if row["seed"] == s)
        assert prev["exact"] and prev["schedule"] == schedule[str(s)]
        assert digest(old/"final.pt")==prev["weights"] and digest(old/"errors.npz")==prev["errors"]
    checks = {tag:check(tag,calendar,plans[17]) for tag in ARMS}
    print("Checks", checks, flush=True)
    paths = [HERE / k for k in ("background_models.py","design.json","fit_inputs.py",
                                  "test_background_models.py")]
    paths += [PREVIOUS / k for k in ("lock.json","evaluate.py","reproduction.json")]
    paths += [ARCH / k for k in ("contrasts.py","scores.py","fit.py","replay.py","holes.py")]
    lock = dict(sources={p.relative_to(HERE.parent).as_posix():digest(p) for p in paths},
                core=core_sha256, calendar=hashlib.sha256(raw[1].tobytes()).hexdigest(),
                torch=str(t.__version__),gpu=t.cuda.get_device_name(),schedule=schedule,
                checks=checks,steps=N,seeds=SEEDS)
    for d in (WORK,HERE):
        dump(d/"lock.json",lock)
    key = digest(WORK/"lock.json")
    tr.Memory = lambda name: make(name,calendar)
    short = WORK/"pilot"
    short.mkdir(exist_ok=True)
    ref = curve(OLD/"111_17")[0]
    assert ref["step"] == 1000
    passed = []
    for tag in ARMS:
        rec = fit(tag, short, 17, [a[:1000] for a in plans[17]], key)
        delta = np.subtract(rec["monitor"],ref["score"])
        ok = bool(np.isfinite(delta).all() and delta.max()<=1.0)
        dump(HERE/f"pilot_{tag}.json",dict(record=rec, change=delta.tolist(), passed=ok))
        print("Pilot", tag, delta, "passed", ok, flush=True)
        if ok:
            passed.append(tag)
    if only:
        return
    for tag in passed:
        records = {}
        for s in SEEDS:
            folder = WORK/f"{tag}_{s}"
            folder.mkdir(exist_ok=True)
            if s == 17 and not (folder/"last.pt").exists():
                for k in ("log.jsonl","last.pt"):
                    shutil.copyfile(short/folder.name/k, folder/k)
            rec = fit(tag, WORK, s, plans[s], key)
            assert [r["step"] for r in curve(folder)] == list(range(1000,N+1,1000))
            records[str(s)] = rec
        dump(HERE/f"training_{tag}.json",records)
    if len(passed)!=len(ARMS):
        raise ValueError("Inspect failed pilot before continuing")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-only", action="store_true")
    main(p.parse_args().pilot_only)
