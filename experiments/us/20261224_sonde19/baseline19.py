"""Adapt the fixed v5.8 ordinary kriging estimator to each issue time."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from fetch import root

here = Path(__file__).resolve().parent
cfg = json.loads((here / "protocol.json").read_bytes())


def krige(g, q, obs):
    dist = cdist(q[:, :2], g[:, :2]) * 1000
    source = cdist(g[:, :2], g[:, :2]) * 1000
    cov = np.exp(-source / 250.0) + np.eye(len(g)) * 0.01
    result = []
    nearest = []
    for v in obs:
        ok = np.isfinite(v)
        ix = np.where(ok)[0][dist[:, ok].argsort(1)[:, :24]]
        if ix.shape[1] < 24:
            result.append(np.full(len(q), np.nan))
            nearest.append(np.full(len(q), np.nan))
            continue
        km = np.take_along_axis(dist, ix, axis=1)
        k = np.exp(-km / 250.0)
        mat = cov[ix[:, :, None], ix[:, None, :]]
        x = np.linalg.solve(mat, np.stack([k, np.ones_like(k)], -1))
        a, b = x[..., 0], x[..., 1]
        w = a + b * (1 - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True)
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
        scale = np.exp(np.clip((g[ix, 2] - q[:, 2, None]) * 3000 / 2200, -1, 1))
        result.append((w * v[ix] * scale).sum(1))
        nearest.append(km[:, 0])
    return np.array(result), np.array(nearest)


if __name__ == "__main__":
    data = root.parent / "data_v1"
    tr = np.load(data / "train.npy", mmap_mode="r")
    geom = np.load(data / "geometry.npz")["train"].astype(float)
    hours = np.load(data / "hours.npy")
    assert hours[-1] < 438288
    for key in cfg["layouts"]:
        a = np.load(root / f"control_17_{key}.npz")
        ids, times, q = a["ids"], a["times"], a["q"]
        vals = tr[(times - hours[0])[:, None], ids, 0]
        p, near = krige(geom[ids], q.astype(float), vals)
        np.savez(root / f"kriging_{key}.npz", p=p, near=near, times=times, ids=ids)
        print(key, p.shape, flush=True)
