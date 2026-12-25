"""Run locked predictors on nested western networks with missing inputs."""

import argparse, gc, time
from pathlib import Path
import numpy as np
import pandas as pd

from domain import HERE, WORK, dump, digest, read, table, inputs
from predict import infer, load, t
from thinning import sample, check, HOME, REG, FITS, SEEDS, open_plan, filtered, arrays


def inactive(model, tag, data, use):
    small = dict(data, ts=data["ts"][:2], q=data["q"][:20])
    altered = dict(small, g=data["g"].copy())
    altered["g"][~use] = np.random.default_rng(71233).uniform(
        -1, 1, size=(int((~use).sum()), 8)
    )
    a = infer(model, tag, small, device="cpu", bsize=2, law=True)
    b = infer(model, tag, altered, device="cpu", bsize=2, law=True)
    err = max(float(abs(x - y).max()) for x, y in zip(a, b))
    if err > 1.0e-5:
        raise AssertionError((tag, err))
    return err


def run(smoke=False, only=None):
    open_plan()
    check()
    data = inputs()
    ix, layouts = sample(data)[:2]
    if smoke:
        ix = ix[:12]
    rows = []
    for tag in FITS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            if only is not None and only != f"{tag}_{seed}":
                continue
            model, weights = load(tag, seed, "cpu")
            errors = {}
            for n in (48, 96):
                name = f"random_{n}_0"
                m = layouts[name]
                errors[n] = inactive(model, tag, filtered(data, ix, m), m)
            errors[len(data["g"])] = 0.0
            for name, m in {"full": np.ones(len(data["g"]), bool), **layouts}.items():
                f = HOME / name / "cpu" / f"{tag}_{seed}.npz"
                meta = f.with_suffix(".json")
                n = int(m.sum())
                key = dict(
                    registration=digest(REG),
                    code=digest(Path(__file__)),
                    predict=digest(HERE / "predict.py"),
                    core=digest(WORK / "core/wet_field.py"),
                    model=tag,
                    seed=seed,
                    weights=weights,
                    layout=name,
                    issues=len(ix),
                    backend="cpu",
                    batch=4,
                    inactive_check=errors[n],
                )
                if not smoke and meta.exists():
                    old = read(meta)
                    assert old == dict(key, values=digest(f))
                    rows.append(old)
                    continue
                tic = time.monotonic()
                packet = filtered(data, ix, m)
                law = tag == "continued"
                y = infer(model, tag, packet, law=law, bsize=4, device="cpu")
                obs = dict(p=y[0])
                assert obs["p"].shape == (len(ix), 150, 7)
                if law:
                    assert y[1].min() > 0 and y[1].shape == y[0].shape
                    obs.update(s=y[1])
                if not smoke:
                    rec = dict(key, values=arrays(f, **obs))
                    dump(meta, rec)
                    rows.append(rec)
                del y, obs
                print(
                    tag,
                    seed,
                    name,
                    len(ix),
                    errors[n],
                    round(time.monotonic() - tic, 3),
                    flush=True,
                )
                if smoke and name != "full":
                    break
            del model
            gc.collect()
    if not smoke and only is None:
        assert len(rows) == 136
        table(HERE / "thinning_issued.csv", pd.DataFrame(rows))
    elif not smoke:
        assert len(rows) == 17


def collect_members():
    open_plan()
    check()
    layouts = sample(inputs())[1]
    rows = []
    for tag in FITS:
        for seed in SEEDS:
            for name in ["full", *layouts]:
                f = HOME / name / "cpu" / f"{tag}_{seed}.npz"
                record = read(f.with_suffix(".json"))
                assert record["values"] == digest(f) and record["code"] == digest(
                    Path(__file__)
                )
                assert (
                    record["layout"] == name
                    and record["model"] == tag
                    and record["seed"] == seed
                )
                rows.append(record)
    assert len(rows) == 136
    table(HERE / "thinning_issued.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "issue", "index"])
    p.add_argument("--member", choices=[f"{k}_{s}" for k in FITS for s in SEEDS])
    args = p.parse_args()
    if args.stage == "index":
        collect_members()
    else:
        run(args.stage == "smoke", args.member)
