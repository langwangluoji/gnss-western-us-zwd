"""Geometric controls and support at the issue hour. No verification series."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from domain import HERE, STORE, inputs, digest, dump, read

FILE = STORE / "predicted/geostatistics.npz"
MODELS = ("kriging", "idw", "nearest", "kriging_raw", "idw_raw")


def spatial_inputs(g, q):
    source = cdist(g[:, :2], g[:, :2]) * 1e3
    distances = cdist(q[:, :2], g[:, :2]) * 1e3
    height = (g[None, :, 2] - q[:, None, 2]) * 3000
    lift = np.exp(np.clip(height / 2200, -1, 1))
    covariance = np.exp(-source / 250) + 0.01 * np.eye(len(g))
    return covariance, distances, height, lift


def kriging(covariance, dx, observed, k=24):
    """Closed-form solution of the ordinary kriging Lagrangian."""
    if observed.sum() < k:
        raise ValueError("Fewer than 24 measured sites")
    ids = np.flatnonzero(observed)[dx[:, observed].argsort(1)[:, :k]]
    d = np.take_along_axis(dx, ids, axis=1)
    c = np.exp(-d / 250)
    system = covariance[ids[:, :, None], ids[:, None, :]]
    sol = np.linalg.solve(system, np.stack([c, np.ones_like(c)], -1))
    a, b = sol[..., 0], sol[..., 1]
    w = a + b * (1 - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True)
    np.testing.assert_allclose(w.sum(-1), 1, rtol=0, atol=5e-11)
    return ids, w


def solve(g, q, obs):
    cov, dx, height, lift = spatial_inputs(g, q)
    valid = np.isfinite(obs)
    patterns, inverse = np.unique(valid, axis=0, return_inverse=True)
    index = inverse.ravel()
    n, m = len(obs), len(q)
    result = {k: np.empty((n, m)) for k in MODELS}
    # IDW includes all active sites. Missing values carry zero weight.
    w = 1 / (dx**2 + 25.0)
    level = np.nan_to_num(obs)
    mass = valid @ w.T
    result["idw"] = level @ (lift * w).T / mass
    result["idw_raw"] = level @ w.T / mass
    meta = {
        k: np.empty((n, m))
        for k in ("km", "dh", "within100", "interior", "nearest_id", "km24", "eff_idw")
    }
    meta["eff_idw"] = mass**2 / (valid @ (w * w).T)
    for pattern, ok in enumerate(patterns):
        ii = np.flatnonzero(index == pattern)
        ids, b = kriging(cov, dx, ok)
        val = obs[ii][:, ids]
        h = np.take_along_axis(lift, ids, axis=1)
        d = np.take_along_axis(dx, ids, axis=1)
        result["kriging"][ii] = ((b * h) * val).sum(-1)
        result["kriging_raw"][ii] = (b * val).sum(-1)
        result["nearest"][ii] = h[:, 0] * val[:, :, 0]
        meta["km"][ii] = d[:, 0]
        meta["km24"][ii] = d[:, -1]
        meta["dh"][ii] = np.take_along_axis(height, ids, axis=1)[:, 0]
        meta["within100"][ii] = (dx[:, ok] <= 100).sum(-1)
        meta["nearest_id"][ii] = ids[:, 0]
        hull = ConvexHull(g[ok, :2]).equations
        meta["interior"][ii] = ((q[:, :2] @ hull[:, :2].T + hull[:, 2]) <= 1e-11).all(
            -1
        )
    assert all(np.isfinite(v).all() for v in (*result.values(), *meta.values()))
    return result, meta


def audit(g, q, obs, result):
    cov, d, h, lift = spatial_inputs(g, q)
    samples = np.unique(np.linspace(0, len(obs) - 1, 12, dtype=int))
    rows = np.unique(np.linspace(0, len(q) - 1, 18, dtype=int))
    errors = []
    for i in samples:
        measured = np.flatnonzero(np.isfinite(obs[i]))
        for j in rows:
            r = measured[np.argsort(d[j, measured])[:24]]
            dist = d[j, r]
            a = np.ones((25, 25))
            a[-1, -1] = 0
            a[:24, :24] = cov[np.ix_(r, r)]
            w = np.linalg.solve(a, np.r_[np.exp(-dist / 250), 1])[:-1]
            estimates = dict(
                kriging=w @ (obs[i, r] * lift[j, r]),
                kriging_raw=w @ obs[i, r],
                nearest=obs[i, r[0]] * lift[j, r[0]],
            )
            for name, fac in (("idw", lift[j, measured]), ("idw_raw", 1.0)):
                estimates[name] = np.average(
                    obs[i, measured] * fac, weights=1 / (25 + d[j, measured] ** 2)
                )
            errors.extend([abs(x - result[k][i, j]) for k, x in estimates.items()])
    assert max(errors) < 2e-9
    return max(errors)


def generate():
    sample = inputs()
    g, q = sample["g"].astype(float), sample["q"].astype(float)
    idx = sample["ts"] - int(sample["start"])
    z = sample["z"].astype(float)
    obs = z[idx]
    result, meta = solve(g, q, obs)
    diff = audit(g, q, obs, result)
    # State definitions use only historical and contemporaneous reference records.
    meta["count"] = np.isfinite(obs).sum(-1)
    meta["variation"] = np.nanmedian(np.abs(obs - z[idx - 6]), axis=1)
    meta["history_count"] = np.isfinite(z[idx[:, None] + np.arange(-6, 1)]).sum((1, 2))
    closest = cdist(q[:, :2], g[:, :2]).argmin(-1)
    meta["scheduled_nearest_observed"] = np.isfinite(obs[:, closest])
    assert np.isfinite(meta["variation"]).all()
    if (STORE / "verification").exists():
        raise ValueError("Do not issue new forecasts after release")
    FILE.parent.mkdir(exist_ok=True, parents=True)
    if not FILE.is_file():
        np.savez(FILE, **result, **meta)
    with np.load(FILE) as stored:
        for name, v in dict(**result, **meta).items():
            np.testing.assert_array_equal(stored[name], v)
    rec = dict(
        code=digest(Path(__file__)),
        data=digest(FILE),
        packed=read(HERE / "reference_snapshot.json")["packed"],
        shape=list(obs.shape),
        max_error_mm=diff,
        stations=len(q),
        methods=MODELS,
        km=np.quantile(meta["km"], [0, 0.25, 0.5, 0.75, 1]).tolist(),
        interior=meta["interior"].mean(),
        support_counts=np.quantile(meta["within100"], [0, 0.25, 0.5, 0.75, 1]).tolist(),
        variation=np.quantile(meta["variation"], [0.25, 0.5, 0.75, 0.9]).tolist(),
    )
    dump(FILE.with_suffix(".json"), rec)
    print(rec, flush=True)


if __name__ == "__main__":
    generate()
