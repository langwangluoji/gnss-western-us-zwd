"""2016-2018 reference-only fits using the archived paired GNSS trainer."""

import argparse
import json
import sys

import numpy as np
import torch as t

from motion import BACKBONES, make
from world import HERE, OUT, PRIOR, sha, write_json

DESIGN = json.loads((HERE / "real_design.json").read_bytes())
ARMS = tuple(DESIGN["models"][2:])
WORK = OUT / "real"
TRAINING = (
    "protocol.json",
    "architecture.json",
    "real_design.json",
    "world.py",
    "motion.py",
    "transfer.py",
    "test_motion.py",
    "mechanism/manifest.json",
    "../20261229_attention_field/real_models.py",
    "../20261229_attention_field/real_train.py",
    "../20261229_attention_field/real_replay.py",
    "../20261229_attention_field/score_real.py",
)


def make_arm(arm):
    backbone, key = arm.split("_")
    return make(backbone, {"S": "signed", "U": "unsigned"}[key], axes=2)


def trigger():
    import csv

    folder = HERE / "mechanism"
    m = json.loads((folder / "manifest.json").read_bytes())
    assert all(sha(HERE / k) == v for k, v in m["sources"].items())
    assert sha(folder / "templates.csv") == m["published"]["templates"]
    with (folder / "templates.csv").open(encoding="utf8") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if int(r["h"]) == 0 and r["output"] == "point"
        ]
    assert len(rows) == 8
    for seed in DESIGN["seeds"]:
        recovery = 1 - sum(float(r[f"gate{seed}_excess"]) for r in rows) / sum(
            float(r["equal_excess"]) for r in rows
        )
        assert (
            abs(recovery - m["gate_recovery"][str(seed)]) < 1.0e-9 and recovery >= 0.1
        )
    assert m["may_transfer_by_gate"]


def bind():
    """Redirect only this process. Old result directories remain untouched."""
    if not __debug__:
        raise RuntimeError("Run Python without -O")
    trigger()
    sys.path.insert(0, str(PRIOR))
    import real_train as engine
    import real_replay as archive

    archive.DEST = WORK
    archive.REPLAY = WORK / "replay.json"
    engine.ARMS = ARMS
    engine.make_arm = make_arm
    assert archive.SEEDS == DESIGN["seeds"] and archive.N == DESIGN["steps"]
    return archive, engine


def start_hashes(engine, b, seed):
    def start(arm):
        t.manual_seed(seed)
        return make(b, arm, axes=2)

    base, u, s = map(start, ("native", "unsigned", "signed"))
    t.testing.assert_close(u.state_dict(), s.state_dict(), atol=0, rtol=0)
    t.testing.assert_close(base.state_dict(), u.base.state_dict(), atol=0, rtol=0)
    return dict(
        original=engine.digest(base.state_dict()),
        augmented=engine.digest(u.state_dict()),
    )


def safety(r, arm):
    args, y = r.j.obs.batch(*(a[0] for a in r.tr.schedule(17, 2)))
    assert not args[-1].isfinite().any() and args[0].shape[-1] == 337
    t.manual_seed(17)
    base = make(arm.split("_")[0], "native").cuda()
    t.manual_seed(17)
    net = make_arm(arm).cuda()
    with t.no_grad():
        parent = base(*args)
    pred, level, params = net(*args)
    t.testing.assert_close((pred, level, params), parent, rtol=0, atol=0)
    loss = 0.5 * sum(
        r.tr.objective(
            pred[i : i + 1], level[i : i + 1], y[i : i + 1], args[2][i : i + 1], arm
        )
        for i in range(2)
    )
    loss = loss + 0.035 * r.tr.composite(pred, params, y, args[2]) + 0.35 * net.penalty
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    grad = net.motion.projection.grad.abs().sum(1)
    assert grad.min() > 0
    net.motion.projection.data.fill_(0.15)
    net.zero_grad()
    clean = net(*args)
    clean[0].square().mean().backward()
    direct = net.motion.coef.grad.abs().sum()
    assert direct > 0 and direct.isfinite()
    with t.no_grad():
        dirty = args[0].masked_fill(~args[3].unsqueeze(-1), 500.0)
        t.testing.assert_close(
            net(dirty, *args[1:-1], t.randn_like(args[-1])), clean, atol=0, rtol=0
        )
    assert sum(p.numel() for p in net.motion.parameters()) == 17
    return dict(
        parameters=sum(p.numel() for p in net.parameters()),
        extra=17,
        projection_grad=grad.tolist(),
        coefficient_grad=float(direct),
        initial_change_mm=0.0,
        loss=float(loss.detach()),
    )


def freeze(r, engine):
    if not r.REPLAY.exists():
        r.replay()
    schedules = r.verify_replay()
    sources = {k: sha(HERE / k) for k in TRAINING}
    sources.update(replay=sha(r.REPLAY), core=r.core_sha256)
    starts = {
        f"{b}_{s}": start_hashes(engine, b, s) for s in r.SEEDS for b in BACKBONES
    }
    past = r.read(OUT.parent / "attention_field/real/lock.json")
    for k, v in starts.items():
        assert v["original"] == past["starts"][k]["original"]
    payload = dict(
        sources=sources,
        starts=starts,
        seeds=r.SEEDS,
        steps=r.N,
        schedules={str(k): v for k, v in schedules.items()},
    )
    path = WORK / "lock.json"
    if path.exists():
        old = r.read(path)
        assert all(old[k] == v for k, v in payload.items()) and list(
            old["checks"]
        ) == list(ARMS)
    checks = {arm: safety(r, arm) for arm in ARMS}
    print("contract and gradients", checks, flush=True)
    t.cuda.empty_cache()
    if not path.exists():
        write_json(path, dict(**payload, checks=checks))
    return sha(path), schedules, starts


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("replay", "check", "fit"))
    p.add_argument("--arm", choices=(*ARMS, "all"), default="all")
    p.add_argument("--seed", type=int, choices=DESIGN["seeds"])
    p.add_argument("--steps", type=int, choices=(1000, 26000), default=26000)
    p.add_argument(
        "--inspected", action="store_true", help="after reviewing a flagged 1k test"
    )
    args = p.parse_args()
    r, engine = bind()
    if args.action == "replay":
        return r.replay()
    locked = freeze(r, engine)
    if args.action == "fit":
        engine.train(r, args, *locked)
        if args.steps == 26000 and args.arm == "all" and args.seed is None:
            receipts = [
                r.validate_archive(WORK / f"{a}_{s}", 26000, locked[0])
                for a in ARMS
                for s in r.SEEDS
            ]
            assert (
                len(receipts) == 8
                and np.isfinite([rec["monitor"] for rec in receipts]).all()
            )
            print("all 8 paired terminal fits complete")


if __name__ == "__main__":
    run()
