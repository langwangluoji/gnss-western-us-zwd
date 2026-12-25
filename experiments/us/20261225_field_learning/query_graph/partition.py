"""Subset consistency in the seven-lead networks on the same query thirds as IGNNK.

Do not use these recomputations instead of the saved predictions for accuracy.
"""

from pathlib import Path
import argparse, io, sys
import torch as t
import numpy as np
import pandas as pd
from time import monotonic

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from domain import HERE, STORE, WORK, digest, dump, read, immutable, table, inputs
from predict import load, infer
from catalog import PRED, SEEDS

DEST = STORE / "partition"
ORDER = 251225


def compute(sample, model, tag, order):
    p = infer(model, tag, sample, device="cpu", bsize=3)[0]
    split = np.empty_like(p)
    for idx in np.split(order, 3):
        modified = {**sample, "q": sample["q"][idx], "names": sample["names"][idx]}
        split[:, idx] = infer(model, tag, modified, device="cpu", bsize=3)[0]
    return p, split


def run(smoke):
    t.set_num_threads(2)
    if (STORE / "verification").exists():
        raise RuntimeError("Before verification only")
    sample = inputs()
    order = np.random.default_rng(ORDER).permutation(len(sample["q"]))
    with np.load(WORK / "kriging_ig/issued_lift_17.npz") as pkt:
        np.testing.assert_array_equal(order, pkt["order"])
    ix = np.arange(len(sample["ts"]))
    if smoke:
        ix = ix[::350]
        sample = {**sample, "ts": sample["ts"][ix]}
    rows = []
    for tag in ("111", "attention"):
        for seed in SEEDS:
            source = PRED / f"{tag}_{seed}.npz"
            assert digest(source) == read(source.with_suffix(".json"))["data"]
            out = DEST / f"{tag}_{seed}.npz"
            meta = out.with_suffix(".json")
            args = dict(
                tag=tag,
                seed=seed,
                gpu=digest(source),
                code=digest(__file__),
                infer=digest(HERE / "predict.py"),
                inputs=digest(STORE / "references.npz"),
                core=digest(WORK / "core/wet_field.py"),
                permutation=ORDER,
                device="cpu",
                batch=3,
                torch=str(t.__version__),
            )
            if not smoke and meta.exists():
                record = read(meta)
                assert record["args"] == args and record["sha"] == digest(out)
                with np.load(out) as f:
                    p, a = f["full"], f["third"]
            else:
                model, sha = load(tag, seed, "cpu")
                tic = monotonic()
                p, a = compute(sample, model, tag, order)
                if not smoke:
                    buf = io.BytesIO()
                    np.savez(
                        buf,
                        full=p,
                        third=a,
                        order=order,
                        ts=sample["ts"],
                        names=sample["names"],
                    )
                    immutable(out, buf.getvalue())
                    dump(meta, dict(args=args, weights=sha, sha=digest(out)))
                print(tag, seed, len(p), round(monotonic() - tic, 2), flush=True)
            with np.load(source) as f:
                gpu = f["p"][ix].astype(float)
            for label, delta in (
                ("partition", p.astype(float) - a),
                ("execution", p.astype(float) - gpu),
            ):
                assert np.isfinite(delta).all()
                for lead in range(7):
                    d = np.abs(delta[..., lead])
                    rows.append(
                        dict(
                            model=tag,
                            seed=seed,
                            lead=lead,
                            case=label,
                            values=d.size,
                            mae=d.mean(),
                            p50=np.median(d),
                            p95=np.quantile(d, 0.95),
                            rms=np.sqrt(np.square(d).mean()),
                            maximum=d.max(),
                            over_01=int((d > 0.01).sum()),
                        )
                    )
                print(label, float(np.abs(delta).max()), flush=True)
            if smoke:
                break
    if not smoke:
        table(DIR / "query_checks.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
