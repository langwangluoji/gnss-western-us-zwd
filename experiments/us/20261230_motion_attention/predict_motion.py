"""Frozen inference. Inputs are explicitly limited to past reports, static sites, and clock."""

from collections import defaultdict
import json

import numpy as np
import torch as t

from fit_motion import BACKBONES, ARMS, SEEDS, folder, guard, verify
from motion import Joint, expand, make
from panel_motion import CACHE
from world import HERE, OUT, sha, write_json

PRED = OUT / "predictions" / "inference_v2"


def members():
    for b in BACKBONES:
        for seed in SEEDS:
            for arm in ARMS:
                yield b, arm, seed


def get_net(b, arm, seed, device="cuda"):
    path = folder(b, arm, seed)
    rec = verify(path)
    assert (rec["backbone"], rec["arm"], rec["seed"]) == (b, arm, seed)
    net = make(b, arm)
    state = t.load(path / "last.pt", weights_only=True, map_location="cpu")
    assert state["step"] == rec["updates"] and state["lock"] == rec["lock"]
    net.load_state_dict(state["net"])
    if arm != "native":
        net.motion.capture = True
    return net.to(device).eval(), rec


@t.no_grad()
def infer(net, obs, xy, query, issue, device="cuda"):
    n = len(obs)
    rows = defaultdict(list)
    geo = t.from_numpy(xy).to(device)
    q = t.from_numpy(query).to(device)
    x = t.from_numpy(obs).to(device)
    clock = t.from_numpy(issue).to(device)
    # A fixed evaluation batch avoids changing accumulation as panels change.
    for i in range(0, n, 64):
        raw = x[i : i + 64]
        inp = expand(
            raw,
            geo.expand(len(raw), -1, -1),
            q.expand(len(raw), -1, -1),
            clock[i : i + 64],
        )
        pred = net(*inp)[0]
        rows["pred"].append(45 * pred)
        if isinstance(net, Joint):
            part = net.motion
            rows["gate"].append(part.gate.squeeze(-1))
            rows["unit"].append(45 * part.unit.squeeze(-2))
            rows["even"].append(45 * part.even)
            rows["odd"].append(45 * part.odd)
    return {k: t.cat(v).cpu().numpy() for k, v in rows.items()}


def metadata(name, b, arm, seed):
    p = PRED / name / f"{b}_{arm}_{seed}.npz"
    info = dict(
        panel=sha(CACHE / f"{name}.json"),
        code=sha(HERE / "predict_motion.py"),
        fit=sha(folder(b, arm, seed) / "receipt.json"),
        backbone=b,
        arm=arm,
        seed=seed,
    )
    return p, info


def stored(name, b, arm, seed):
    p, info = metadata(name, b, arm, seed)
    prior = json.loads(p.with_suffix(".json").read_bytes())
    if prior["inputs"] != info or prior["hash"] != sha(p):
        raise ValueError(f"Invalid inference outputs for {p.name}")
    with np.load(p) as f:
        return dict(f)


def predict(name, r):
    (PRED / name).mkdir(parents=True, exist_ok=True)
    for b, arm, seed in members():
        path, info = metadata(name, b, arm, seed)
        if path.with_suffix(".json").exists():
            stored(name, b, arm, seed)
            continue
        net, rec = get_net(b, arm, seed)
        rows = defaultdict(list)
        for k in range(len(r["obs"])):
            if k % 96 == 0:
                guard()
            values = infer(net, *(r[key][k] for key in ("obs", "xy", "query", "issue")))
            for col, pred in values.items():
                if not np.isfinite(pred).all():
                    raise FloatingPointError(col)
                rows[col].append(pred)
        arrays = {k: np.stack(v) for k, v in rows.items()}
        if arm != "native":
            np.testing.assert_allclose(
                arrays["odd"],
                arrays["unit"] * arrays["gate"][..., None],
                rtol=2e-6,
                atol=1e-5,
            )
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, **arrays)
        temp.replace(path)
        write_json(path.with_suffix(".json"), dict(inputs=info, hash=sha(path)))
        print("frozen", name, path.name, len(r["obs"]), rec["updates"], flush=True)
        del net
        t.cuda.empty_cache()
