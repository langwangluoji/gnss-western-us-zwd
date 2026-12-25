"""Run trained and post-hoc adjacency switches through the identical 150/50 protocol."""

from functools import partial
import argparse
import pandas as pd
import torch as t

from directed import DIR, LOCAL, KM, MODES, METHODS, SEEDS, predict, digest, read
import issue_ig as base
import train_ig as src
from domain import WORK, STORE, inputs, table, dump


def run(smoke):
    if (STORE / "verification").exists():
        raise RuntimeError("Before release only")
    t.set_num_threads(2)
    data = inputs()
    original = WORK / "kriging_ig"
    assert base.PRIVATE == src.PRIVATE == original
    rows = []
    for trained in [False] if smoke else [False, True]:
        for mode in MODES:
            # Only the weight source and walk matrix differ from the original.
            src.PRIVATE = LOCAL / mode if trained else original
            base.PRIVATE = LOCAL / ("trained" if trained else "switched") / mode
            assert base.PRIVATE.is_relative_to(LOCAL)
            base.estimator = partial(predict, mode=mode)
            for method in METHODS:
                for seed in SEEDS:
                    bundle = base.PRIVATE / f"issued_{method}_{seed}.npz"
                    receipt = bundle.with_suffix(".json")
                    if not smoke and receipt.is_file():
                        record = read(receipt)
                        assert record["predictions"] == digest(bundle) and record[
                            "driver"
                        ] == digest(__file__)
                    else:
                        result = base.issue(data, method, KM, seed, smoke)
                        record = dict(
                            **result,
                            mode=mode,
                            refit=trained,
                            driver=digest(__file__),
                            layer=digest(DIR / "directed.py"),
                        )
                        if not smoke:
                            dump(receipt, record)
                    if mode == "separate":
                        assert record["maximum"] < 0.005
                    rows.append(record)
                    if smoke:
                        break
    if not smoke:
        assert len(rows) == 24
        table(DIR / "predictions.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
