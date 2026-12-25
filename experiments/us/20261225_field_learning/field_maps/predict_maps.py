"""Keep the four predetermined examples distinct from station scores."""

from pathlib import Path
import io, sys
import torch as t
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from domain import HERE, ROOT, STORE, WORK, digest, read, inputs, immutable, table
from predict import load, infer

LOCAL = STORE / "maps"


def run():
    assert not (STORE / "verification").exists()
    t.set_num_threads(2)
    original = inputs()
    config = read(DIR / "geometry.json")
    assert digest(LOCAL / "grid.npz") == config["grid"]
    assert all(digest(ROOT / k) == v for k, v in config["inputs"].items())
    with np.load(LOCAL / "grid.npz") as grid:
        q, ts = grid["q"], grid["ts"]
        np.testing.assert_array_equal(original["ts"][grid["idx"]], ts)
    rows = []
    for tag in ("111", "continued"):
        model, key = load(tag, 17, "cpu")
        with t.no_grad():

            def batch(q1, n):
                # Dummy names are never inputs to an embedding or other model tensor.
                sample = {**original, "ts": ts, "q": q1, "names": np.arange(len(q1))}
                return infer(
                    model, tag, sample, law=(tag == "continued"), device="cpu", bsize=n
                )

            summary = [batch(q[j : j + 256], 2) for j in range(0, len(q), 256)]
            arrays = [np.concatenate(x, axis=1) for x in zip(*summary)]
            order = np.random.default_rng(9015).permutation(len(q))[:112]
            other = batch(q[order], 1)
            check = {}
            values = {}
            for label, x, y in zip(("p", "s", "r", "f"), arrays, other):
                assert x.shape[:3] == (4, len(q), 7) and np.isfinite(x).all()
                check[label] = float(np.abs(x[:, order] - y).max())
                np.testing.assert_allclose(
                    x[:, order],
                    y,
                    rtol=2.0e-5,
                    atol=1.0e-3 if label in ("s", "p") else 2.0e-5,
                )
                values[label] = x
        buf = io.BytesIO()
        np.savez(buf, ts=ts, **values)
        path = LOCAL / f"{tag}.npz"
        immutable(path, buf.getvalue())
        for stat, v in check.items():
            rows.append(
                dict(
                    model=tag,
                    seed=17,
                    cases=len(ts),
                    grid_count=len(q),
                    tensor=stat,
                    sample_count=len(order),
                    max_change=v,
                    driver=digest(__file__),
                    inference=digest(HERE / "predict.py"),
                    network=digest(WORK / "core/wet_field.py"),
                    weights=key,
                    estimates=digest(path),
                    grid=config["grid"],
                    reference=config["reference"],
                )
            )
        print(tag, check, flush=True)
    table(DIR / "map_estimates.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    run()
