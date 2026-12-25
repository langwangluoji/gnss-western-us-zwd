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


def run(smoke=False):
    open_plan()
    check()
    data = inputs()
    ix, layouts = sample(data)[:2]
    if smoke:
        ix = ix[:12]
    rows = []
    for tag in FITS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            model, weights = load(tag, seed, "cpu")
            errors = {}
            for n in (48, 96):
                name = f"random_{n}_0"
                m = layouts[name]
                errors[n] = inactive(model, tag, filtered(data, ix, m), m)
            model.to("cuda")
            for name, m in layouts.items():
                f = HOME / name / f"{tag}_{seed}.npz"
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
                y = infer(model, tag, packet, law=law, bsize=5)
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
                if smoke:
                    break
            del model
            gc.collect()
            t.cuda.empty_cache()
    if not smoke:
        assert len(rows) == 128
        table(HERE / "thinning_issued.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "issue"])
    run(p.parse_args().stage == "smoke")
