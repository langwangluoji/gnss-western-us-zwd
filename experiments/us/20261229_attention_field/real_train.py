"""Paired 2016-2018 fits on one local GPU. Run from the repository root."""

import argparse
import hashlib
import json
import shutil
import time

import numpy as np
import torch as t

from real_models import ARMS, BACKBONES, HERE, core_sha256, make, make_arm

PILOT = 1000


def digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(json.dumps([k, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def paired_start(backbone, seed):
    def state(variant):
        t.manual_seed(seed)
        return make(backbone, variant).state_dict()

    base, c, d = map(state, ("base", "C", "D"))
    t.testing.assert_close(c, d, atol=0, rtol=0)
    t.testing.assert_close(base, {k: c[k] for k in base}, atol=0, rtol=0)
    assert digest(c) == digest(d)
    return dict(original=digest(base), augmented=digest(c))


def safety(r, arm):
    tr = r.tr
    args, y = r.j.obs.batch(*(a[0] for a in tr.schedule(17, 2)))
    assert not args[-1].isfinite().any()
    t.manual_seed(17)
    ref = make(arm.split("_")[0], "base").cuda()
    t.manual_seed(17)
    net = make_arm(arm).cuda()
    with t.no_grad():
        origin = ref(*args)
    out = net(*args)
    pred, level, par = out
    t.testing.assert_close(out, origin, atol=0, rtol=0)
    loss = (
        sum(
            tr.objective(
                pred[i : i + 1], level[i : i + 1], y[i : i + 1], args[2][i : i + 1], arm
            )
            for i in range(2)
        )
        * 0.5
        + 0.035 * tr.composite(pred, par, y, args[2])
        + 0.35 * net.penalty
    )
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    branch = net.history_read
    grad = float(branch.gate.grad.abs().sum())
    assert grad > 0
    with t.no_grad():
        # Test isolation with an open branch, since zero projection hides leakage.
        branch.gate.fill_(0.1)
        clean = net(*args)
        dirty = args[0].masked_fill(~args[3].unsqueeze(-1), 450.0)
        t.testing.assert_close(
            net(dirty, *args[1:-1], t.randn_like(args[-1])), clean, atol=0, rtol=0
        )
    extra = sum(p.numel() for p in branch.parameters())
    assert extra == 586
    return dict(
        parameters=sum(p.numel() for p in net.parameters()),
        extra=extra,
        gate_grad_l1=grad,
        init_max_mm=0.0,
        loss=float(loss.detach()),
    )


def lock_inputs(r):
    if not r.REPLAY.exists():
        r.replay()
    schedules = r.verify_replay()
    files = [
        "protocol.json",
        "score_design.json",
        "real_design.json",
        "real_models.py",
        "real_replay.py",
        "real_train.py",
        "test_real_models.py",
    ]
    sources = {f: r.sha(HERE / f) for f in files}
    sources.update(replay=r.sha(r.REPLAY), core=core_sha256)
    starts = {f"{b}_{s}": paired_start(b, s) for b in BACKBONES for s in r.SEEDS}
    payload = dict(
        sources=sources,
        starts=starts,
        seeds=r.SEEDS,
        steps=r.N,
        schedules={str(k): v for k, v in schedules.items()},
    )
    path = r.DEST / "lock.json"
    if path.exists():
        locked = r.read(path)
        assert all(locked[k] == v for k, v in payload.items()), (
            "Real run inputs changed"
        )
        assert list(locked["checks"]) == list(ARMS)
    checks = {arm: safety(r, arm) for arm in ARMS}
    print("CUDA checks", checks, flush=True)
    t.cuda.empty_cache()
    if not path.exists():
        r.write(path, dict(**payload, checks=checks))
    return r.sha(path), schedules, starts


def curve(folder):
    return [
        json.loads(line) for line in (folder / "log.jsonl").read_bytes().splitlines()
    ]


def resume_step(r, folder, arm, steps):
    # The historical trainer replaces last.pt just before appending log.jsonl.
    # Recover a missing final monitor if interrupted between those two writes.
    checkpoint = folder / "last.pt"
    path = folder / "log.jsonl"
    if not checkpoint.exists():
        assert not path.exists()
        return 0
    state = t.load(checkpoint, map_location="cpu", weights_only=True)
    step = state["step"]
    assert state["variant"] == arm and step in range(PILOT, steps + 1, PILOT)
    rows = path.read_bytes().splitlines() if path.exists() else []
    if rows:
        try:
            json.loads(rows[-1])
        except json.JSONDecodeError:
            rows.pop()
    prior = [json.loads(line)["step"] for line in rows]
    if prior == list(range(PILOT, step, PILOT)):
        net = make_arm(arm).cuda()
        net.load_state_dict(state["net"])
        with t.no_grad():
            score = r.tr.macro(r.tr.evaluate(net))[[0, 6]]
        assert np.isfinite(score).all()
        row = dict(
            step=step, score=score.tolist(), best=state["best"], wait=state["wait"]
        )
        rows.append(json.dumps(row).encode())
        print("Restored monitor from checkpoint", arm, step, flush=True)
    else:
        assert prior == list(range(PILOT, step + 1, PILOT))
        if path.read_bytes().endswith(b"\n"):
            return step
    tmp = folder / "curve.tmp"
    tmp.write_bytes(b"\n".join(rows) + b"\n")
    tmp.replace(path)
    return step


def run_one(r, root, arm, seed, plan, lock, starts):
    folder = root / f"{arm}_{seed}"
    receipt = folder / "receipt.json"
    steps = len(plan[0])
    if receipt.exists():
        rec = r.validate_archive(folder, steps, lock)
        assert (rec["arm"], rec["seed"]) == (arm, seed)
        assert rec["checkpoint"] == r.sha(folder / "last.pt")
        assert rec["schedule"] == r.plan_hash(plan)
        return rec
    r.tr.out = root
    t.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    resumed = resume_step(r, folder, arm, steps)
    if not (folder / "done").exists():
        r.tr.train(seed, arm, plan)
    log = curve(folder)
    assert [p["step"] for p in log] == list(range(PILOT, steps + 1, PILOT))
    assert np.isfinite([p["score"] for p in log]).all()
    state = t.load(folder / "last.pt", map_location="cpu", weights_only=True)
    assert state["step"] == steps and state["variant"] == arm
    final = t.load(folder / "final.pt", map_location="cpu", weights_only=True)
    t.testing.assert_close(final, state["net"], rtol=0, atol=0)
    backbone = arm.split("_")[0]
    control = r.original(backbone, seed)
    with np.load(folder / "errors.npz") as z, np.load(control / "errors.npz") as ref:
        assert not np.isinf(z["errors"]).any()
        assert np.array_equal(np.isfinite(z["errors"]), np.isfinite(ref["errors"]))
        assert all(np.array_equal(z[k], ref[k]) for k in ("origins", "layouts"))
    rec = dict(
        arm=arm,
        seed=seed,
        steps=steps,
        lock=lock,
        resumed_from=resumed,
        last_session_s=time.monotonic() - start,
        peak_allocated=t.cuda.max_memory_allocated(),
        monitor=log[-1]["score"],
        initial=starts[f"{backbone}_{seed}"]["augmented"],
        schedule=r.plan_hash(plan),
        weights=r.sha(folder / "final.pt"),
        dev=r.sha(folder / "errors.npz"),
        curve=r.sha(folder / "log.jsonl"),
        checkpoint=r.sha(folder / "last.pt"),
    )
    r.write(receipt, rec)
    print(rec, flush=True)
    t.cuda.empty_cache()
    return rec


def resume_pilot(r, pilot, arm, record):
    folder = r.DEST / f"{arm}_17"
    folder.mkdir(exist_ok=True)
    if (folder / "last.pt").exists():
        return
    # Install the optimizer/weights last so an interrupted copy is restartable.
    for file, key in (("log.jsonl", "curve"), ("last.pt", "checkpoint")):
        tmp = folder / "resume.tmp"
        shutil.copyfile(pilot / folder.name / file, tmp)
        assert r.sha(tmp) == record[key]
        tmp.replace(folder / file)


def train(r, args, lock, schedules, starts):
    r.tr.Memory = make_arm
    pilot = r.DEST / "pilot"
    pilot.mkdir(exist_ok=True)
    plans = {s: r.tr.schedule(s, r.N) for s in r.SEEDS}
    assert {s: r.plan_hash(v) for s, v in plans.items()} == schedules
    tags = ARMS if args.arm == "all" else (args.arm,)
    records, flags = {}, []
    for arm in tags:
        baseline = curve(r.original(arm.split("_")[0], 17))[0]
        assert baseline["step"] == PILOT
        records[arm] = run_one(
            r, pilot, arm, 17, [a[:PILOT] for a in plans[17]], lock, starts
        )
        delta = np.subtract(records[arm]["monitor"], baseline["score"])
        assert delta.shape == (2,) and np.isfinite(delta).all()
        print("Pilot delta in mm at 0 and 6 hours", arm, delta, flush=True)
        if delta.max() > 1.0:
            flags.append(arm)
    if flags and not args.inspected:
        raise RuntimeError(f"Inspect the step-1000 monitor before continuing: {flags}")
    if args.steps == PILOT:
        return
    assert args.steps == r.N
    for arm in tags:
        for seed in r.SEEDS if args.seed is None else [args.seed]:
            if seed == 17:
                resume_pilot(r, pilot, arm, records[arm])
            run_one(r, r.DEST, arm, seed, plans[seed], lock, starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("replay")
    modes.add_parser("check")
    fit = modes.add_parser("train")
    fit.add_argument("--arm", choices=["all", *ARMS], default="all")
    fit.add_argument("--seed", type=int, choices=[17, 42])
    fit.add_argument("--steps", type=int, choices=[PILOT, 26000], default=26000)
    fit.add_argument(
        "--inspected",
        action="store_true",
        help="Resume after inspection of a flagged pilot.",
    )
    args = parser.parse_args()
    if args.mode == "train" and args.steps == PILOT and args.seed == 42:
        parser.error("Only seed 17 has a pilot.")
    import real_replay as r

    if args.mode == "replay":
        return r.replay()
    locked = lock_inputs(r)
    if args.mode == "train":
        train(r, args, *locked)


if __name__ == "__main__":
    main()
