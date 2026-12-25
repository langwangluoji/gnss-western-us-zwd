"""Chronological whitening and positive-definite field innovations."""

import itertools

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from domain import HERE, GF, STORE, read, dump, table, digest
from dependence import LENGTHS, VERTICAL, geometry, simplex, DATA

FIT = HERE / "innovation_fit.json"
TYPES = ("stationary", "both")


def trajectory(f, r, local=False):
    """Single-site unit-diagonal correlation or its local (unshared) component."""
    # Last two axes are time, factor and time, time respectively.
    n = f.shape[-2]
    assert r.shape == f.shape[:-1]
    assert np.abs(r).max() < 1 and np.isfinite(f).all()
    corr = f @ f.swapaxes(-1, -2)
    rest = 1 - np.diagonal(corr, axis1=-2, axis2=-1)
    if not np.all(rest > 0):
        raise ValueError("Non-positive trajectory variance")
    tmp = np.ones_like(corr)
    # The k-th AR step uses r[k]. The first output is not a transition.
    for k in range(1, n):
        tmp[..., k, :k] = tmp[..., k - 1, :k] * r[..., k, None]
        tmp[..., :k, k] = tmp[..., k, :k]
    tmp *= np.sqrt(rest[..., None, :] * rest[..., :, None])
    if not local:
        tmp += corr
    return tmp


def standardized(err, scale, L):
    """Whiten each observed prefix without allowing later residuals to enter."""
    valid = np.logical_and.accumulate(np.isfinite(err), axis=-1)
    b = np.where(valid, err / scale, 0.0)
    solved = np.linalg.solve(L, b[..., None])[..., 0]
    return np.where(valid, solved, np.nan)


def examples():
    # No evaluation labels from other years. Bind the finite mask to the source.
    replay = read(HERE / "development_replay.json")
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    cal = read(HERE / "dependence_fit.json")
    scale = np.asarray(cal["scale"])
    geom = np.load(DATA / "geometry.npz")
    q = geom["dev"].astype(float)
    ts = np.asarray(cfg["origins"])
    assert ts.min() >= 429528 and ts.max() + 6 < 438288
    pos = ts - int(np.load(DATA / "hours.npy")[0])
    truth = np.load(DATA / "dev.npy", mmap_mode="r")[
        pos[:, None] + np.arange(7), :, 0
    ].transpose(0, 2, 1)
    z = np.load(DATA / "train.npy", mmap_mode="r")
    d = cdist(q[:, :2], q[:, :2]) * 1000
    a, b = np.where(np.triu((d > 0) & (d <= 150), 1))
    data = {}
    for rep in replay:
        key, seed = rep["layout"], rep["seed"]
        ids = cfg["split"]["layouts"][key]
        if key not in data:
            data[key] = (geom["train"][ids], np.isfinite(z[pos[:, None], ids, 0]), [])
        path = STORE / "development" / f"{seed}_{key}.npz"
        assert digest(path) == rep["data"]
        with np.load(path) as x:
            f = x["f"].astype(float)
            r = x["r"].astype(float)
            s = x["s"] * scale
            err = truth - x["p"]
        R = trajectory(f, r)
        np.testing.assert_allclose(np.diagonal(R, axis1=-2, axis2=-1), 1.0, atol=1e-8)
        u = standardized(err, s, np.linalg.cholesky(R))
        np.testing.assert_allclose(
            u[..., 0], err[..., 0] / s[..., 0], atol=1.0e-7, equal_nan=True
        )
        data[key][2].append(u)
    assert len(data) == 3 and all(len(row[2]) == 2 for row in data.values())
    return q, a, b, data


def fit():
    q, a, b, data = examples()
    im = {}
    for key, (_, _, sets) in data.items():
        u = np.stack(sets)
        prod = u[:, :, a, :] * u[:, :, b, :]
        mask = np.isfinite(prod)
        im[key] = (
            mask.sum(axis=0).reshape(-1, 7).astype(float),
            np.nansum(prod, axis=0).reshape(-1, 7),
            np.nansum(prod**2, axis=(0, 1, 2)),
        )
    candidates = []
    chosen = {name: [None] * 7 for name in TYPES}
    for km, height in itertools.product(LENGTHS, VERTICAL):
        norm = np.zeros((7, 2, 2))
        rhs = np.zeros((7, 2))
        count = np.zeros(7)
        ss = np.zeros(7)
        for key, (g, valid, _) in data.items():
            x, y = geometry(g, q, valid, a, b, km, height)
            design = np.stack([np.broadcast_to(x, y.shape), y], axis=-1).reshape(-1, 2)
            m, v, s = im[key]
            count += m.sum(0)
            rhs += v.T @ design
            ss += s
            norm[:, 0, 0] += m.T @ (design[:, 0] ** 2)
            norm[:, 1, 1] += m.T @ (design[:, 1] ** 2)
            norm[:, 0, 1] += m.T @ (design[:, 0] * design[:, 1])
        norm[:, 1, 0] = norm[:, 0, 1]
        for h in range(7):
            for name, which in zip(TYPES, ([0], [0, 1])):
                w, delta = simplex(norm[h] / count[h], rhs[h] / count[h], which)
                row = dict(
                    family=name,
                    lead=h,
                    km=km,
                    height=height,
                    stationary=float(w[0]),
                    conditioned=float(w[1]),
                    local=float(1 - w.sum()),
                    pairs=int(count[h]),
                    loss=float(ss[h] / count[h] + delta),
                    gain=float(-delta),
                )
                candidates.append(row)
                old = chosen[name][h]
                if old is None or row["loss"] < old["loss"] - 1e-12:
                    chosen[name][h] = row
    # A separate code path calculated the lead-zero mixture with one more predictor.
    prior = read(HERE / "dependence_fit.json")["models"]
    for tag, other in [("stationary", "stationary"), ("both", "mixture")]:
        expected = prior[other]
        if expected["neural"] == 0:
            for k in (
                "km",
                "height",
                "stationary",
                "conditioned",
                "local",
                "pairs",
                "loss",
                "gain",
            ):
                np.testing.assert_allclose(chosen[tag][0][k], expected[k], atol=1.0e-8)
    table(HERE / "innovation_grid.csv", pd.DataFrame(candidates))
    manifest = {
        k: digest(HERE / k)
        for k in (
            "innovation_plan.json",
            "development_replay.json",
            "dependence_fit.json",
            "innovations.py",
            "dependence.py",
            "innovation_grid.csv",
        )
    }
    dump(FIT, dict(inputs=manifest, models=chosen))
    print(pd.DataFrame(chosen["both"]).to_string(index=False))


if __name__ == "__main__":
    fit()
