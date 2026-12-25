"""All held predictions from western north-only and south-only references."""

import argparse
from time import monotonic
import numpy as np
import pandas as pd
from predict import load, infer, t
from domain import HERE, WORK, digest, read, dump, table, inputs, frame
from thinning import arrays, open_plan
from sector_transfer import REG, HOME, ISSUE, LAYOUTS, FITS, SEEDS, select, check


def names(tag, seed, layout):
    path = HOME / layout / f"{tag}_{seed}.npz"
    return path, path.with_suffix(".json")


def issue(seed):
    open_plan()
    check()
    d = inputs()
    ref, _ = frame()
    ix, states = select(d, ref)
    info = dict(
        seed=seed,
        code=digest(__file__),
        sources=digest(REG),
        predict=digest(HERE / "predict.py"),
        core=digest(WORK / "core/wet_field.py"),
        backend="cpu",
        batch=4,
    )
    assert t.get_num_threads() == 2
    for tag in FITS:
        model, weight = load(tag, seed, "cpu")
        for layout, s in states.items():
            path, record = names(tag, seed, layout)
            meta = dict(info, tag=tag, layout=layout, weights=weight)
            if record.is_file():
                old = read(record)
                assert old == dict(
                    meta, values=digest(path), restriction=old["restriction"]
                )
                continue
            tic = monotonic()
            pred = infer(model, tag, s, device="cpu", bsize=4)[0]
            assert pred.shape == (len(ix), len(d["q"]), 7) and np.isfinite(pred).all()
            index = np.arange(0, len(s["q"]), 7)[::-1]
            small = dict(s, ts=s["ts"][:4], q=s["q"][index].copy())
            direct = infer(model, tag, small, device="cpu", bsize=4)[0]
            error = float(abs(pred[:4, index] - direct).max())
            if error > 1e-3:
                raise ValueError(f"Query restriction changed an output by {error} mm.")
            sha = arrays(path, p=pred)
            dump(record, dict(meta, values=sha, restriction=error))
            print(
                tag,
                seed,
                layout,
                round(monotonic() - tic, 2),
                error,
                sha[:10],
                flush=True,
            )


def collect():
    open_plan()
    check()
    rows = []
    for seed in SEEDS:
        for tag in FITS:
            for layout in LAYOUTS:
                path, file = names(tag, seed, layout)
                rec = read(file)
                assert rec["code"] == digest(__file__) and rec["sources"] == digest(REG)
                assert rec["values"] == digest(path)
                rows.append(rec)
    assert len(rows) == 80
    table(ISSUE, pd.DataFrame(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS)
    opt = p.parse_args()
    if opt.seed is not None:
        issue(opt.seed)
    else:
        collect()
