"""Reuse the CPU optimizer, batch schedule, initialization and validation without changes."""

import argparse
from functools import partial
import numpy as np
import pandas as pd
import torch as t
from directed import (
    DIR,
    ROOT,
    LOCAL,
    KM,
    MODES,
    SEEDS,
    METHODS,
    N,
    train_step,
    predict,
    selftest,
    digest,
)
import train_ig as base
from domain import table, dump


def run(smoke=False):
    t.set_num_threads(2)
    selftest()
    details = base.source()
    for path in ("plan.json", "directed.py", "train.py"):
        f = DIR / path
        details["inputs"][f.relative_to(ROOT).as_posix()] = digest(f)
    details.update(modes=MODES, bandwidths=[KM])
    rows = []
    panel = []
    graph = base.DIR
    chosen = pd.read_csv(graph / "selection.csv")
    assert set(chosen.loc[chosen.selected, "scale"]) == {KM}
    details["selection"] = digest(graph / "selection.csv")
    if not smoke:
        dump(LOCAL / "lock.json", details)
    for seed in SEEDS:
        steps = 120 if smoke else N
        jobs = base.batches(seed, steps)
        for mode in MODES:
            # The host process is dedicated to these variants. Only the kernels
            # used for message passing and the checkpoint root are replaced.
            base.PRIVATE = LOCAL / mode
            base.training = partial(train_step, mode=mode)
            base.estimator = partial(predict, mode=mode)
            if not smoke:
                dump(base.PRIVATE / "lock.json", details)
            for method in METHODS:
                print(mode, method, seed, flush=True)
                rec = base.fit(seed, method, KM, jobs, steps)
                if smoke:
                    continue
                summary = {k: v for k, v in rec.items() if k != "development"}
                rows.append(dict(mode=mode, **summary))
                for item in rec["development"]:
                    panel.append(dict(mode=mode, method=method, seed=seed, **item))
        del jobs
        if smoke:
            return
    summary = pd.DataFrame(panel)
    assert len(rows) == 12 and len(summary) == 36 and np.isfinite(summary.rmse).all()
    table(DIR / "fits.csv", pd.DataFrame(rows))
    table(DIR / "development.csv", summary)
    dump(DIR / "training_lock.json", details)
    print(
        summary.groupby(["mode", "method"]).rmse.mean().round(5).to_string(), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["smoke", "train"])
    run(p.parse_args().mode == "smoke")
