"""Rotate, reflect or suppress the learned displacement in both applications."""

import argparse

import numpy as np
import torch as t

from domain import HERE, STORE, WORK, read, digest, dump, inputs
from predict import infer, load, PRED, SEEDS

TAGS = ("motion_zero", "motion_flip", "motion_rotate")


def reverse(module, args, v):
    return -v


def rotate(module, args, v):
    return t.stack([-v[..., 1], v[..., 0]], dim=-1)


def zero(module, args, v):
    return v * 0


def run(test=False):
    sample = inputs()
    if test:
        sample["ts"] = sample["ts"][:12]
    assert not (STORE / "verification").exists()
    for seed in SEEDS:
        model, weights = load("continued", seed)
        assert model.flow and model.mode == "blind"
        with np.load(PRED / f"continued_{seed}.npz") as f:
            p = f["p"][: len(sample["ts"])]
        assert np.isfinite(p).all()
        short = dict(sample, ts=sample["ts"][:12])
        fresh = infer(model, "continued", short)[0]
        np.testing.assert_allclose(fresh, p[:12], atol=0.002, rtol=1e-5)
        for name, fn in zip(TAGS, (zero, reverse, rotate)):
            file = PRED / f"{name}_{seed}.npz"
            record = file.with_suffix(".json")
            if not test and record.exists():
                assert read(record)["code"] == digest(HERE / "motion.py") and read(
                    record
                )["data"] == digest(file)
                continue
            handle = model.velocity.register_forward_hook(fn)
            y = infer(model, name, sample)[0]
            handle.remove()
            error = np.abs(y.astype(float) - p)
            summary = error.mean((0, 1))
            assert (summary[1:] > 0).all()
            if name == "motion_zero":
                model.flow = False
                comparator = infer(model, "continued", short)[0]
                model.flow = True
                np.testing.assert_allclose(comparator, y[:12], atol=0.002, rtol=1e-5)
            print(name, seed, summary.round(5), flush=True)
            if test:
                continue
            if not file.exists():
                np.savez(file, p=y)
            np.testing.assert_array_equal(y, np.load(file)["p"])
            dump(
                record,
                dict(
                    model=name,
                    seed=seed,
                    data=digest(file),
                    weights=weights,
                    shape=list(y.shape),
                    code=digest(HERE / "motion.py"),
                    common=digest(HERE / "predict.py"),
                    plan=digest(HERE / "representation_plan.json"),
                    core=digest(WORK / "core/wet_field.py"),
                    mean_abs_changes_mm=summary.tolist(),
                    packed=read(HERE / "reference_snapshot.json")["packed"],
                ),
            )
        del model
        t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    run(parser.parse_args().test)
