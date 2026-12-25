"""Portable replay for exact ties in the local 24-source kriging system."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from domain import STORE, HERE, WORK, inputs, read, table, digest, dump
from geostatistics import spatial_inputs, solve, FILE

CHOICES = HERE / "tie_choices.csv"
DEST = STORE / "ties"
BASE = DEST / "alternative.npz"


def location(sample):
    names = sample["refs"].tolist()
    pair = [names.index(s) for s in ("GOL2", "GOLD")]
    assert pair[0] < pair[1] and np.array_equal(*sample["g"][pair, :2])
    return pair


def merge(sample):
    """Keep the GOL2 geometry. Identical heights to within 6 mm."""
    a, b = location(sample)
    z = sample["z"].copy()
    x, y = z[:, a].copy(), z[:, b].copy()
    z[:, a] = np.where(
        np.isfinite(x) & np.isfinite(y), 0.5 * (x + y), np.where(np.isfinite(x), x, y)
    )
    z[:, b] = np.nan
    assert np.array_equal(np.isfinite(z[:, a]), np.isfinite(x) | np.isfinite(y))
    assert not np.isfinite(z[:, b]).any()
    return dict(sample, z=z)


def top(dx, n, preference=None):
    if preference is None:
        return np.argsort(dx, axis=1, kind="stable")[:, :n]
    order = np.argsort(dx, axis=1, kind="stable")
    if np.any(preference):
        assert n == 24 and order.shape[1] > 24
        rows = np.flatnonzero(preference)
        assert np.all(dx[rows, order[rows, 23]] == dx[rows, order[rows, 24]])
        order[rows, 23] = order[rows, 24]
    return order[:, :n]


def policy(nt, nq):
    frame = pd.read_csv(CHOICES, dtype={"prefer_second": str})
    assert (frame["issue"].to_numpy() == np.arange(nt)).all()
    return np.stack(
        [
            np.unpackbits(np.frombuffer(bytes.fromhex(v), np.uint8))[:nq]
            for v in frame.prefer_second
        ]
    ).astype(bool)


def geometric(sample, write):
    g, q = sample["g"].astype(float), sample["q"].astype(float)
    obs = sample["z"][sample["ts"] - int(sample["start"])].astype(float)
    a, b = location(sample)
    cov, d, h, lift = spatial_inputs(g, q)
    order_bits = np.zeros((len(obs), len(q)), bool)
    count = np.zeros_like(order_bits)
    stable = np.empty(order_bits.shape)
    replay = np.empty_like(stable)
    if not write:
        order_bits = policy(len(obs), len(q))
    for i, row in enumerate(obs):
        valid = np.isfinite(row)
        idx = np.flatnonzero(valid)
        dx = d[:, valid]
        ranked = idx[np.argsort(dx, axis=1, kind="stable")]
        tied = (ranked[:, 23] == a) & (ranked[:, 24] == b)
        count[i] = tied
        if write:
            archived = idx[np.argsort(dx, axis=1)]
            order_bits[i] = tied & (archived[:, 23] == b)
        assert not np.any(order_bits[i] & ~tied)
        for flag, dest in [(None, stable), (order_bits[i], replay)]:
            ids = idx[top(dx, 24, flag)]
            km = np.take_along_axis(d, ids, axis=1)
            system = cov[ids[:, :, None], ids[:, None, :]]
            k = np.exp(-km / 250.0)
            v = np.linalg.solve(system, np.stack([k, np.ones_like(k)], axis=2))
            w0, w1 = v[..., 0], v[..., 1]
            w = w0 + w1 * (1 - w0.sum(1, keepdims=True)) / w1.sum(1, keepdims=True)
            dest[i] = (w * np.take_along_axis(lift, ids, axis=1) * row[ids]).sum(1)
    with np.load(FILE) as z:
        difference = np.abs(z["kriging"] - replay)
        np.testing.assert_allclose(z["kriging"], replay, atol=1e-9, rtol=1e-12)
        delta = np.abs(z["kriging"] - stable)
    if write:
        table(
            CHOICES,
            pd.DataFrame(
                dict(
                    issue=np.arange(len(obs)),
                    prefer_second=[
                        v.tobytes().hex() for v in np.packbits(order_bits, axis=1)
                    ],
                )
            ),
        )
    np.testing.assert_array_equal(policy(len(obs), len(q)), order_bits)
    print(
        np.__version__,
        "tie cases",
        count.sum(),
        "second",
        order_bits.sum(),
        "max replay",
        difference.max(),
        "max stable",
        delta.max(),
        "mean absolute",
        delta.mean(),
        flush=True,
    )
    return stable, dict(
        tied=int(count.sum()),
        prefer_second=int(order_bits.sum()),
        n=delta.size,
        max_replay=float(difference.max()),
        max_change=float(delta.max()),
        mean_abs=float(delta.mean()),
        both=int(np.isfinite(obs[:, [a, b]]).all(axis=1).sum()),
        choice_sha=digest(CHOICES),
        pair=["GOL2", "GOLD"],
        delta_height_m=float((g[b, 2] - g[a, 2]) * 3000),
    )


def issue_geometric(write):
    assert not (STORE / "verification").exists()
    sample = inputs()
    stable, rec = geometric(sample, write)
    if not write:
        return
    subsample = merge(sample)
    result, _ = solve(
        sample["g"].astype(float),
        sample["q"].astype(float),
        subsample["z"][sample["ts"] - int(sample["start"])].astype(float),
    )
    DEST.mkdir(exist_ok=True, parents=True)
    options = dict(
        kriging_stable=stable, kriging_merge=result["kriging"], idw_merge=result["idw"]
    )
    if not BASE.exists():
        np.savez(BASE, **options)
    with np.load(BASE) as stored:
        for key, arr in options.items():
            np.testing.assert_array_equal(arr, stored[key])
    dump(
        HERE / "tie_audit.json",
        dict(
            **rec,
            source=digest(Path(__file__)),
            baseline=digest(FILE),
            alternatives=digest(BASE),
            packed=read(HERE / "reference_snapshot.json")["packed"],
        ),
    )


def issue_network():
    import torch as t
    from predict import infer, SEEDS, load, PRED

    assert not (STORE / "verification").exists()
    sample = merge(inputs())
    for seed in SEEDS:
        path = PRED / f"merged_{seed}.npz"
        model, w = load("continued", seed)
        p = infer(model, "continued", sample)[0]
        if not path.exists():
            np.savez(path, p=p)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["p"], p)
        rec = dict(
            model="merged",
            seed=seed,
            shape=list(p.shape),
            weights=w,
            code=digest(Path(__file__)),
            data=digest(path),
            packed=read(HERE / "reference_snapshot.json")["packed"],
            core=digest(WORK / "core/wet_field.py"),
            predict=digest(HERE / "predict.py"),
        )
        dump(path.with_suffix(".json"), rec)
        print(seed, rec["data"], flush=True)
        del model
        t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["archive", "verify", "network"])
    arg = parser.parse_args()
    if arg.task == "network":
        issue_network()
    else:
        issue_geometric(arg.task == "archive")
