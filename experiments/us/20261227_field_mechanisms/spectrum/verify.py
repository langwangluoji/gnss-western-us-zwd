"""Validate published graph band sums and paired contrast tables."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    r = json.loads((HERE / "checks.json").read_bytes())
    spatial = HERE.parent / "spatial"
    source = HERE.parents[1] / "20261225_field_learning"
    prev = json.loads((spatial / "inputs.json").read_bytes())
    assert r["script"] == sha(HERE / "spectrum.py")
    assert r["plan"] == sha(HERE / "plan.json")
    assert r["paired"] == sha(spatial / "paired.py")
    assert r["dev_statistics"] == sha(source / "dev_statistics.py")
    assert r["issues"] == prev["issues"] and r["groups"] == prev["stations"]
    assert r["records"] == prev["trajectories"]
    for seed in (17, 42):
        assert r["residuals"][f"111_{seed}"] == prev["sha256"][f"111_{seed}"]
    for name, expected in r["outputs"].items():
        assert sha(HERE / name) == expected
    assert r["max_parseval_mm2"] < 1e-8 and r["min_relative_eigengap"] > 1e-11
    b = pd.read_csv(HERE / "bands.csv")
    m = pd.read_csv(HERE / "members.csv")
    keys = ["scale_km", "center", "lead", "band"]
    values = ["graph", "attention", "graph_mse", "attention_mse", "gain"]
    assert len(m) == 360 and not m.duplicated(keys + ["seed", "layout"]).any()
    assert len(b) == 60 and not b.duplicated(keys).any()
    for frame, idx, cols in (
        (b, keys, values + ["truth"]),
        (m, keys + ["seed", "layout"], values),
    ):
        assert (frame[[k for k in cols if k != "gain"]] >= 0).all().all()
        np.testing.assert_allclose(
            frame.attention_mse - frame.graph_mse, frame.gain, atol=1e-9
        )
        levels = [k for k in idx if k != "band"]
        sub = frame[frame.band != "total"].groupby(levels)[cols].sum()
        total = frame[frame.band == "total"].set_index(levels)[cols].sort_index()
        np.testing.assert_allclose(sub, total, atol=1e-8, rtol=1e-10)
    grouped = m.groupby(keys)
    scores = b.set_index(keys).sort_index()
    np.testing.assert_allclose(
        grouped[values].mean(), scores[values], atol=1e-8, rtol=1e-10
    )
    np.testing.assert_array_equal(
        grouped.gain.apply(lambda s: (s > 0).sum()), scores.positive
    )
    raw = b[b.center == "raw"]
    assert (
        len(raw) == r["family"] == 30
        and (raw.sim_lo <= raw.gain).all()
        and (raw.gain <= raw.sim_hi).all()
    )
    np.testing.assert_allclose((raw.sim_lo + raw.sim_hi) / 2, raw.gain, atol=1e-9)
    assert b[b.center != "raw"][["sim_lo", "sim_hi"]].isna().all().all()
    print(
        "Verified 177-group membership counts, 360 member rows and 60 spectral summaries."
    )


if __name__ == "__main__":
    main()
