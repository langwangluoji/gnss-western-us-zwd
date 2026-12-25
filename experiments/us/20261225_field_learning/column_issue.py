"""Predict at new stations with the grid-anchored monotone column branches."""

import numpy as np
import torch as t

from domain import HERE, STORE, WORK, inputs, read, digest, dump
from column import Column, TAGS
from predict import PRED, SEEDS, infer


def load_column(name, seed, device="cuda"):
    root = WORK / "column"
    folder = root / f"{name}_{seed}"
    checkpoint = folder / "final.pt"
    rec = read(folder / "receipt.json")
    assert rec["arm"] == name and rec["seed"] == seed and rec["steps"] == 26000
    assert rec["lock"] == digest(root / "lock.json") and rec["weights"] == digest(
        checkpoint
    )
    model = Column(name)
    model.load_state_dict(t.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval(), rec["weights"]


def issue():
    assert not (STORE / "verification").exists()
    sample = inputs()
    for name in TAGS:
        for seed in SEEDS:
            model, weights = load_column(name, seed)
            path = PRED / f"{name}_{seed}.npz"
            if not path.exists():

                def diagnostics(active=model):
                    return (active.column_height, active.column_anchor)

                p, scale, anchor = infer(model, name, sample, hook=diagnostics)
                np.savez(path, p=p, scale=scale, anchor=anchor)
            with np.load(path) as f:
                p, scale, anchor = [f[k] for k in ("p", "scale", "anchor")]
            assert p.shape == (len(sample["ts"]), len(sample["q"]), 7)
            assert scale.min() >= 1 and scale.max() <= 4
            expected = anchor * np.exp(-sample["q"][None, :, 6:7] / scale)
            np.testing.assert_allclose(p, expected, rtol=1e-6, atol=0.0001)
            dump(
                path.with_suffix(".json"),
                dict(
                    model=name,
                    seed=seed,
                    code=digest(HERE / "column_issue.py"),
                    implementation=digest(HERE / "column.py"),
                    common=digest(HERE / "predict.py"),
                    core=digest(WORK / "core/wet_field.py"),
                    data=digest(path),
                    parameters=sum(v.numel() for v in model.parameters()),
                    weights=weights,
                    packed=read(HERE / "reference_snapshot.json")["packed"],
                    shape=list(p.shape),
                    law=False,
                    device="cuda",
                    minimum_mm=float(p.min()),
                    max_difference_mm=float(np.max(np.abs(p - expected))),
                ),
            )
            print(name, seed, "mean scale (km)", float(scale.mean()), flush=True)
            del model
            t.cuda.empty_cache()


if __name__ == "__main__":
    issue()
