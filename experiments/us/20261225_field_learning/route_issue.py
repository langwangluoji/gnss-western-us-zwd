"""Predictions and fit receipts for nested scoring head interventions."""

from time import monotonic
import io
import numpy as np
import pandas as pd
import torch as t
from domain import HERE, WORK, STORE, read, digest, inputs, immutable, table
from route_model import Route, ROUTES
from predict import infer, SEEDS


def issue():
    assert not (STORE / "verification").exists()
    sample = inputs()
    base = WORK / "route"
    dest = STORE / "route"
    lock = digest(base / "lock.json")
    rows = []
    for tag in ROUTES:
        for seed in SEEDS:
            trained = base / f"{tag}_{seed}"
            rec = read(trained / "receipt.json")
            assert rec["arm"] == tag and rec["seed"] == seed and rec["steps"] == 26000
            assert rec["lock"] == lock and rec["weights"] == digest(
                trained / "final.pt"
            )
            net = Route(tag)
            net.load_state_dict(
                t.load(trained / "final.pt", weights_only=True, map_location="cpu")
            )
            assert sum(p.numel() for p in net.parameters()) == 471883
            tic = monotonic()
            pred = infer(net.cuda().eval(), tag, sample)[0]
            assert (
                pred.shape == (len(sample["ts"]), len(sample["q"]), 7)
                and np.isfinite(pred).all()
            )
            buf = io.BytesIO()
            np.savez(buf, p=pred, ts=sample["ts"], names=sample["names"])
            path = dest / f"{tag}_{seed}.npz"
            immutable(path, buf.getvalue())
            rows.append(
                dict(
                    model=tag,
                    seed=seed,
                    training=digest(trained / "receipt.json"),
                    estimates=digest(path),
                    issue=digest(__file__),
                    inference=digest(HERE / "predict.py"),
                    weights=rec["weights"],
                    references=digest(STORE / "references.npz"),
                    lock=lock,
                )
            )
            print(tag, seed, round(monotonic() - tic, 1), flush=True)
            del net
            t.cuda.empty_cache()
    table(HERE / "route_issued.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    issue()
