"""Issue the 24-hour inductive controls using only the frozen reference file."""

import argparse
import io
import time
import numpy as np
import pandas as pd
import torch as t
from schedule_ig import DIR, PRIVATE, SEEDS, METHODS, BANDWIDTHS, digest, read
from train_ig import fold_paths, source
from diffusion_model import Reconstruction, estimator, LENGTH
from domain import STORE, inputs, immutable, table

BATCH_SEED = 251225


def verify_development():
    record = read(DIR / "training_lock.json")
    assert source() == {
        **record,
        "seeds": SEEDS,
        "methods": METHODS,
        "bandwidths": BANDWIDTHS,
    }
    locks = digest(PRIVATE / "lock.json")
    assert locks == digest(DIR / "training_lock.json")
    rows = []
    for method in METHODS:
        for km in BANDWIDTHS:
            for seed in SEEDS:
                weights, receipt, curve, dev = fold_paths(method, km, seed)
                row = read(receipt)
                assert row["lock"] == locks and row["method"] == method
                assert row["seed"] == seed and row["scale"] == km
                for kind, p in (("weights", weights), ("curve", curve), ("valid", dev)):
                    assert row[kind] == digest(p)
                for r in row["development"]:
                    rows.append(dict(method=method, scale=km, seed=seed, **r))
    archive = pd.read_csv(DIR / "development.csv")
    keys = ["method", "scale", "seed", "layout"]
    df = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(
        archive.sort_values(keys).reset_index(drop=True),
        df[archive.columns].sort_values(keys).reset_index(drop=True),
        rtol=1e-10,
        atol=1e-9,
    )
    scores = df.groupby(["method", "scale"]).rmse.mean().unstack()
    idx = pd.read_csv(DIR / "selection.csv").set_index(["method", "scale"])
    pd.testing.assert_frame_equal(scores, idx.rmse.unstack(), rtol=1e-10, atol=1e-9)
    for method, km in scores.idxmin(axis=1).items():
        assert idx.loc[(method, km), "selected"]
    assert idx.selected.sum() == 2
    return scores.idxmin(axis=1).astype(int).to_dict()


@t.inference_mode()
def issue(sample, method, km, seed, smoke=False):
    state, receipt, _, _ = fold_paths(method, km, seed)
    assert read(receipt)["weights"] == digest(state)
    net = Reconstruction()
    net.load_state_dict(t.load(state, map_location="cpu", weights_only=True))
    net.eval()
    ts = sample["ts"]
    if smoke:
        ts = ts[::154]
    g, q, z = (t.tensor(sample[k], dtype=t.float32) for k in ("g", "q", "z"))
    idx = t.tensor(ts - int(sample["start"]), dtype=t.long)
    assert int(idx.min()) >= LENGTH - 1 and int(idx.max()) < len(z)
    queries = np.random.default_rng(BATCH_SEED).permutation(len(q))
    assert len(q) == 150
    index = t.tensor(queries.copy(), dtype=t.long)
    start = time.monotonic()
    full, split = [], []
    checks = []
    for step, i in enumerate(idx.split(8)):
        x = z[i[:, None] + t.arange(1 - LENGTH, 1)].transpose(1, 2)
        ref = t.ones(x.shape[:2], dtype=t.bool)

        def run(j):
            _, p = estimator(
                net,
                ref,
                x,
                g.expand(len(i), -1, -1),
                q[j].expand(len(i), -1, -1),
                km,
                method,
            )
            return p

        all_values = run(slice(None))
        part = t.empty_like(all_values)
        for j in index.split(50):
            part[:, j] = run(j)
        if step % 17 == 0:
            checks.append(float((run(index) - all_values[:, index]).abs().max()))
        full.append(all_values.numpy())
        split.append(part.numpy())
    p = np.concatenate(full)
    a = np.concatenate(split)
    assert (
        p.shape == a.shape == (len(ts), len(q))
        and np.isfinite(p).all()
        and np.isfinite(a).all()
    )
    diff = np.abs(p.astype(float) - a.astype(float))
    assert max(checks) < 0.005, max(checks)
    rec = dict(
        method=method,
        scale=km,
        seed=seed,
        batch_seed=BATCH_SEED,
        sites=len(q),
        origins=len(ts),
        mae=diff.mean(),
        p50=np.quantile(diff, 0.5),
        p95=np.quantile(diff, 0.95),
        maximum=diff.max(),
        rms=np.sqrt((diff**2).mean()),
        permutation_error=max(checks),
        permutation_checks=len(checks),
        prediction_seconds=time.monotonic() - start,
        weights=digest(state),
        references=digest(STORE / "references.npz"),
        code=digest(__file__),
    )
    if not smoke:
        buf = io.BytesIO()
        np.savez(buf, ts=ts, names=sample["names"], full=p, third=a, order=queries)
        path = PRIVATE / f"issued_{method}_{seed}.npz"
        immutable(path, buf.getvalue())
        rec["predictions"] = digest(path)
    print(method, km, seed, len(ts), rec["mae"], max(checks), flush=True)
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "issue"])
    control = parser.parse_args().mode
    t.set_num_threads(2)
    sample = inputs()
    if control == "smoke":
        for method in METHODS:
            issue(sample, method, 100, 17, True)
    else:
        chosen = verify_development()
        print("Selected bandwidths", chosen, flush=True)
        records = [
            issue(sample, k, int(chosen[k]), seed) for k in METHODS for seed in SEEDS
        ]
        table(DIR / "issued.csv", pd.DataFrame(records))
