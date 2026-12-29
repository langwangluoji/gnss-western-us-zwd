"""Paired simulation after terminal training. The model sees only reports, geometry and issue."""

from collections import defaultdict
from itertools import product
import json

import numpy as np
import pandas as pd
import torch
from fit_motion import BACKBONES, SEEDS, guard, lock
from pair_read import cases, make, ARMS, WORK, DEST, sources
from pair_score import metrics, summarize
from pair_train import source as training_source
from predict_motion import infer
from world import draw, conditional, write_json, VELOCITY, MEAN, sha


def panel():
    rows = []
    a = defaultdict(list)
    for law, start, n, v in (("M", 900, 24, VELOCITY), ("still", 1100, 8, np.zeros(2))):
        for (k, geo, mask), g in cases(range(start, start + n)):
            b = draw(g, [511249, k], 128, v)
            p, _, _, m, *_ = conditional(g, b.obs, v)
            if law == "still":
                np.testing.assert_allclose(p, 0.5, rtol=0, atol=1e-10)
            rows.append(dict(template=k, layout=geo, mask=mask, law=law))
            for key, x in dict(
                obs=b.obs,
                xy=g.xy,
                q=g.q,
                issue=b.issue,
                direction=b.sign,
                post=m,
                target=b.target - MEAN,
            ).items():
                a[key].append(x)
    values = {k: np.stack(v) for k, v in a.items()}
    assert len(rows) == 384 and values["obs"].shape == (384, 128, 16, 13)
    return pd.DataFrame(rows), values


def inputs(b, arm, seed, expected):
    path = WORK / "synthetic" / f"{b}_{arm}_{seed}"
    rec = json.loads((path / "receipt.json").read_bytes())
    spec = json.loads((path / "lock.json").read_bytes())
    assert rec["lock"] == sha(path / "lock.json") and rec["checkpoint"] == sha(
        path / "last.pt"
    )
    assert spec["source"] == expected and spec["steps"] == rec["updates"] == 8000
    assert (spec["arm"], spec["backbone"], spec["seed"]) == (arm, b, seed)
    return path, spec | rec


def predict(b, arm, net_path, record, data, destination, src):
    stamp = destination.with_suffix(".json")
    info = dict(checkpoint=record["checkpoint"], sources=src)
    if not stamp.exists():
        state = torch.load(net_path / "last.pt", weights_only=True, map_location="cpu")
        assert state["step"] == 8000 and state["lock"] == record["lock"]
        net = make(b, arm)
        net.load_state_dict(state["net"])
        if arm != "native":
            net.motion.capture = True
        net = net.eval().cuda()
        results = defaultdict(list)
        for j in range(len(data["obs"])):
            if j % 96 == 0:
                guard()
            items = infer(net, *(data[k][j] for k in ("obs", "xy", "q", "issue")))
            if arm != "native":
                np.testing.assert_allclose(
                    items["odd"],
                    items["gate"][..., None] * items["unit"],
                    rtol=2e-6,
                    atol=1e-5,
                )
            for key in ("pred", "gate", "odd"):
                if key in items:
                    results[key].append(items[key])
        tmp = destination.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **{k: np.stack(v) for k, v in results.items()})
        tmp.replace(destination)
        write_json(stamp, info | dict(hash=sha(destination)))
        del net
        torch.cuda.empty_cache()
    assert json.loads(stamp.read_bytes()) == info | dict(hash=sha(destination))
    with np.load(destination, allow_pickle=False) as arr:
        p = arr["pred"]
        odd = arr["odd"] if arm != "native" else np.zeros_like(p)
        gate = arr["gate"] if arm != "native" else np.zeros_like(p[..., 0])
    assert all(np.isfinite(v).all() for v in (p, odd, gate))
    return p, odd, gate


def main():
    torch.set_num_threads(1)
    expected = training_source()
    src = sources(
        "pair_train.py",
        "pair_gate.py",
        "pair_read_results/gate/manifest.json",
        "fit_motion.py",
        "pair_evaluate.py",
        "predict_motion.py",
        "pair_score.py",
    )
    paths = {k: inputs(*k, expected) for k in product(BACKBONES, ARMS, SEEDS)}
    for b, seed in product(BACKBONES, SEEDS):
        runs = [paths[b, arm, seed][1] for arm in ARMS]
        for k in ("train", "monitor", "initial_native"):
            assert len({r[k] for r in runs}) == 1
        assert len({r["initial"] for r in runs[1:]}) == 1
    dest = WORK / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    records = [x[1] for x in paths.values()]
    lock(dest / "record.json", dict(sources=src, records=records))
    table, arrays = panel()
    scores = []
    hashes = {}
    for (b, arm, seed), (path, entry) in paths.items():
        fname = dest / (path.name + ".npz")
        values = predict(b, arm, path, entry, arrays, fname, src)
        hashes[path.name] = sha(fname)
        out = metrics(table, arrays, *values)
        scores.append(out.assign(backbone=b, arm=arm, seed=seed))
        print(path.name, len(table), "cases evaluated", flush=True)
    mech, native = summarize(scores)
    write_json(DEST / "runs.json", records)
    write_json(
        DEST / "manifest.json",
        dict(
            sources=src,
            tables={
                k + ".csv": sha(DEST / (k + ".csv"))
                for k in ("means", "layouts", "units", "primary")
            },
            runs=sha(DEST / "runs.json"),
            predict_hashes=hashes,
            mechanism=mech,
            native=native,
            overall=mech and native,
            scope="Independent synthetic correction only. Three-report staggered, zero-lead point excess, six simultaneous contrasts. 2 seeds, 2 geometries, 24 templates. Diagnostics descriptive. No GNSS observations.",
            private=sha(WORK / "scores.csv"),
        ),
    )


if __name__ == "__main__":
    main()
