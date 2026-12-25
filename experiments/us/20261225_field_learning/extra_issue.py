"""Blind application of extra single-pathway controls."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch as t

from domain import HERE, WORK, STORE, inputs, read, dump, digest
from pathway import Pathway, TAGS
from predict import infer, SEEDS, PRED


def load(tag, seed, device):
    root = WORK / "pathway"
    source = root / f"{tag}_{seed}"
    rec = read(source / "receipt.json")
    model = Pathway(tag)
    file = source / "final.pt"
    assert rec["arm"] == tag and rec["seed"] == seed and rec["steps"] == 26000
    assert rec["lock"] == digest(root / "lock.json") and rec["weights"] == digest(file)
    model.load_state_dict(t.load(file, map_location="cpu", weights_only=True))
    return model.to(device).eval(), rec["weights"]


def issue():
    assert not (STORE / "verification").exists()
    sample = inputs()
    source = Path(__file__)
    PRED.mkdir(exist_ok=True, parents=True)
    for tag in TAGS:
        for seed in SEEDS:
            start = monotonic()
            outfile = PRED / f"{tag}_{seed}.npz"
            record = outfile.with_suffix(".json")
            if record.exists():
                old = read(record)
                assert old["code"] == digest(source) and old["data"] == digest(outfile)
                continue
            model, weights = load(tag, seed, "cuda")
            y = infer(model, tag, sample)[0]
            assert y.shape == (len(sample["ts"]), len(sample["q"]), 7)
            if not outfile.exists():
                np.savez(outfile, p=y)
            with np.load(outfile) as f:
                np.testing.assert_array_equal(y, f["p"])
            info = dict(
                model=tag,
                seed=seed,
                weights=weights,
                code=digest(source),
                common=digest(HERE / "predict.py"),
                pathway=digest(HERE / "pathway.py"),
                packed=read(HERE / "reference_snapshot.json")["packed"],
                data=digest(outfile),
                parameters=sum(p.numel() for p in model.parameters()),
                device="cuda",
                core=digest(WORK / "core/wet_field.py"),
                shape=list(y.shape),
                law=False,
            )
            dump(record, info)
            print(tag, seed, round(monotonic() - start, 1), flush=True)
            del model
            t.cuda.empty_cache()


if __name__ == "__main__":
    issue()
