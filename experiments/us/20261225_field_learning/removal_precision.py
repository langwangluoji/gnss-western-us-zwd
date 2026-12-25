"""Full-precision, query-matched follow-up to the failed TF32 shape audit."""

import argparse
from time import monotonic
import numpy as np
import torch as t

from domain import HERE, STORE, WORK, inputs, digest, read, dump
from predict import PRED, load, infer, SEEDS
from removal import PATH, ROOT, inference

DEST = STORE / "removal_fp32"


def quantiles(diff):
    return np.quantile(np.abs(diff), [0.5, 0.95, 0.999, 1.0]).tolist()


def audit_tf32(ix):
    # Preserve the original failure at its original threshold.
    prior = ROOT / "continued_17.npz"
    base = PRED / prior.name
    if not prior.exists():
        return None
    with np.load(prior) as result, np.load(base) as data:
        diff = result["p"][0] - data["p"][ix]
        stats = quantiles(diff)
        return dict(
            quantiles_mm=stats,
            passed=(stats[2] < 0.025 and stats[3] < 0.25),
            baseline=digest(base),
            result=digest(prior),
            mean_abs_mm=float(abs(diff).mean()),
            above_025=int((abs(diff) > 0.025).sum()),
            n=diff.size,
        )


def issue(smoke=False, batch=6):
    assert not (STORE / "verification").exists()
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.set_float32_matmul_precision("highest")
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
    sample = inputs()
    record = read(ROOT / "plan.json")
    assert digest(PATH) == record["data"]
    assert digest(HERE / "removal.py") == record["code"]
    with np.load(PATH) as plan:
        original = plan["ix"]
        sel = np.array([0, 8, 51, 97, 125]) if smoke else np.arange(len(original))
        ix, rm = original[sel], plan["removed"][:, sel]
    sub = dict(sample, ts=sample["ts"][ix])
    logs = dict(
        old=audit_tf32(original),
        plan=digest(PATH),
        device=t.cuda.get_device_name(),
        tf32_matmul=False,
        tf32_cudnn=False,
        batch=batch,
        comparisons={},
    )
    if not smoke:
        DEST.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        tic = monotonic()
        name = f"continued_{seed}.npz"
        file = DEST / name
        receipt = file.with_suffix(".json")
        if not smoke and receipt.exists():
            info = read(receipt)
            assert digest(file) == info["data"] and info["code"] == digest(
                HERE / "removal_precision.py"
            )
            logs["comparisons"][str(seed)] = info
            continue
        model, weights = load("continued", seed)
        ref = infer(model, "continued", sub, bsize=batch)[0]
        with t.inference_mode():
            out = inference(model, sample, ix, rm, batch, False)
        shape = quantiles(out[0] - ref)
        with np.load(PRED / name) as frozen:
            old = quantiles(ref - frozen["p"][ix])
        print(
            seed,
            "within full precision",
            shape,
            "full minus default",
            old,
            "mean absolute changes",
            np.abs(out - out[:1]).mean((1, 2, 3)),
            round(monotonic() - tic, 2),
            flush=True,
        )
        assert shape[2] < 0.025 and shape[3] < 0.25
        if not smoke:
            if not file.exists():
                np.savez(file, p=out)
            with np.load(file) as archive:
                np.testing.assert_array_equal(archive["p"], out)
            info = dict(
                seed=seed,
                plan=digest(PATH),
                weights=weights,
                packed=record["packed"],
                data=digest(file),
                shape=list(out.shape),
                code=digest(HERE / "removal_precision.py"),
                implementation=digest(HERE / "removal.py"),
                predict=digest(HERE / "predict.py"),
                core=digest(WORK / "core/wet_field.py"),
                precision_mm=old,
                within_precision_mm=shape,
                mean_absolute_change_by_lead_mm=np.abs(out - out[:1])
                .mean((1, 2), dtype=float)
                .tolist(),
            )
            logs["comparisons"][str(seed)] = info
            dump(receipt, info)
        del model
        t.cuda.empty_cache()
    if not smoke:
        dump(HERE / "removal_audit.json", logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    issue(parser.parse_args().smoke)
