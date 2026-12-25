"""Pooled time-dependence control. Fit using only the 2019 replay."""

from time import monotonic
import argparse

import numpy as np
import pandas as pd

from domain import HERE, STORE, GF, read, digest, table, dump
from dependence import DATA
from innovations import standardized
from likelihood import BASIS, batches, optimize, check


def train_inputs():
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    scale = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    geometry = np.load(DATA / "geometry.npz")
    ts = np.array(cfg["origins"])
    assert ts.min() >= 429528 and ts.max() + 6 < 438288
    pos = ts - int(np.load(DATA / "hours.npy")[0])
    truth = np.load(DATA / "dev.npy", mmap_mode="r")[
        pos[:, None] + np.arange(7), :, 0
    ].transpose(0, 2, 1)
    z = np.load(DATA / "train.npy", mmap_mode="r")
    data = {}
    second = np.zeros((7, 7))
    count = 0
    for row in read(HERE / "development_replay.json"):
        key = row["layout"]
        idx = cfg["split"]["layouts"][key]
        if key not in data:
            data[key] = (
                geometry["train"][idx],
                np.isfinite(z[pos[:, None], idx, 0]),
                [],
            )
        file = STORE / "development" / f"{row['seed']}_{key}.npz"
        assert digest(file) == row["data"]
        with np.load(file) as p:
            e = (truth - p["p"]) / (p["s"] * scale)
        stack = e[np.isfinite(e).all(2)]
        count += len(stack)
        second += stack.T @ stack
        data[key][2].append(e)
    moment = second / count
    diag = np.sqrt(np.diag(moment))
    corr = moment / (diag[:, None] * diag[None])
    lower = np.linalg.cholesky(corr)
    for _, _, values in data.values():
        for i, item in enumerate(values):
            values[i] = standardized(item, np.ones_like(item), lower)
    white = np.vstack(
        [v[np.isfinite(v).all(-1)] for _, _, vs in data.values() for v in vs]
    )
    np.testing.assert_allclose(
        white.T @ white / count,
        np.linalg.inv(lower) @ moment @ np.linalg.inv(lower).T,
        atol=5.0e-10,
    )
    return geometry["dev"].astype(float), data, moment, corr, count


def fit(smoke):
    q, data, moment, corr, count = train_inputs()
    panel = []
    for entry in batches(q, data):
        panel.append(entry)
        if smoke and len(panel) == 7:
            break
    err = check(panel[:5])
    output = []
    weights = []
    start = monotonic()
    print(len(panel), count, err, corr[0].round(4), flush=True)
    for k in range(1 if smoke else 7):
        fits = [optimize(panel, k, "field_ml", s) for s in range(2)]
        best = min(fits, key=lambda a: a["objective"])
        weights.append([best[b] for b in BASIS])
        output.extend(fits)
        print(k, np.round(weights[-1], 4), round(monotonic() - start, 2), flush=True)
    if smoke:
        return
    baseline = read(HERE / "likelihood_fit.json")["models"]["field_ml"]
    np.testing.assert_allclose(weights[0], baseline[0], rtol=1e-5, atol=1e-5)
    assert len(panel) == 540
    table(HERE / "trajectory_weights.csv", pd.DataFrame(output))
    files = [
        "trajectory_plan.json",
        "trajectory_fit.py",
        "likelihood_fit.json",
        "trajectory_weights.csv",
        "development_replay.json",
        "likelihood.py",
    ]
    dump(
        HERE / "trajectory_fit.json",
        dict(
            files={k: digest(HERE / k) for k in files},
            complete_vectors=count,
            panels=len(panel),
            moment=moment.tolist(),
            correlation=corr.tolist(),
            basis=BASIS,
            weights=weights,
            derivative_gap=err,
        ),
    )


def fitted():
    data = read(HERE / "trajectory_fit.json")
    assert tuple(data["basis"]) == BASIS
    for k, sha in data["files"].items():
        assert digest(HERE / k) == sha
    return np.array(data["correlation"]), np.array(data["weights"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    fit(parser.parse_args().smoke)
