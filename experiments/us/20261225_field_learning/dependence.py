"""Estimate correlations at fixed Gaussian marginals from 2019 held sites only.

The normalized reference-conditioned kernel is a Schur complement. All
space-time extensions preserve positive semidefiniteness by construction.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from domain import GF, HERE, digest, read, dump, table

DATA = GF / "data_v1"
ARCHIVE = GF / "v56_transport"
LENGTHS = (30, 75, 150, 300, 600)
VERTICAL = (0.8, 2.5, None)
SEEDS = (17, 42)
FAMILIES = {"shrink": [0], "stationary": [1], "conditioned": [2], "mixture": [0, 1, 2]}


def kernel(a, b, radius, height_km):
    r = cdist(a[:, :2], b[:, :2]) * 1000.0 / radius
    if height_km is not None:
        r += 3.0 * np.abs(a[:, None, 2] - b[None, :, 2]) / height_km
    return np.exp(-r)


def conditional(qq, qr, rr, valid):
    """Conditional correlation for unobserved locations after a noisy support sample."""
    if not valid.any():
        return qq
    obs = rr[np.ix_(valid, valid)] + 0.05 * np.eye(valid.sum())
    L = cholesky(obs, lower=True, check_finite=False)
    a = solve_triangular(L, qr[:, valid].T, lower=True, check_finite=False)
    cov = qq - a.T @ a
    std = np.sqrt(np.diag(cov))
    if not np.all(std > 0):
        raise ValueError("Non-positive conditional variance")
    return cov / (std[:, None] * std[None, :])


def geometry(g, q, mask, first, second, radius, height_km):
    """Return only requested site pairs, once per distinct availability pattern."""
    g, q = g.astype(float), q.astype(float)
    qq = kernel(q, q, radius, height_km)
    qr = kernel(q, g, radius, height_km)
    rr = kernel(g, g, radius, height_km)
    patterns, order = np.unique(mask, axis=0, return_inverse=True)
    adjusted = np.stack([conditional(qq, qr, rr, m)[first, second] for m in patterns])
    return qq[first, second], adjusted[order.ravel()]


def simplex(normal, rhs, which):
    """Solve the convex three-variable least-squares problem by face enumeration."""
    best = 0.0
    params = np.zeros(len(rhs))
    for n in range(1, len(which) + 1):
        for subset in itertools.combinations(which, n):
            ix = list(subset)
            matrix = normal[np.ix_(ix, ix)]
            target = rhs[ix]
            a = np.linalg.solve(matrix, target)
            direction = np.linalg.solve(matrix, np.ones(n))
            for candidate in [a, a + direction * ((0.99 - a.sum()) / direction.sum())]:
                if candidate.min() < -1e-9 or candidate.sum() > 0.99 + 1e-9:
                    continue
                trial = np.zeros_like(params)
                trial[ix] = np.maximum(candidate, 0)
                risk = trial @ normal @ trial - 2 * trial @ rhs
                if risk < best:
                    params = trial
                    best = risk
    return params, best


def learn():
    contract = GF / "tongji_v3/formal_01/contract.json"
    cfg = read(contract)
    geom = np.load(DATA / "geometry.npz")
    q = geom["dev"].astype(float)
    z = np.load(DATA / "train.npy", mmap_mode="r")
    dev = np.load(DATA / "dev.npy", mmap_mode="r")
    ts = np.array(cfg["origins"])
    assert ts.min() >= 429528 and ts.max() + 6 < 438288 and len(ts) == 180
    pos = ts - int(np.load(DATA / "hours.npy")[0])
    truth = dev[pos[:, None] + np.arange(7), :, 0].transpose(0, 2, 1)
    d = cdist(q[:, :2], q[:, :2]) * 1000
    a, b = np.where(np.triu((d > 0) & (d <= 150), 1))
    archive = {}
    inputs = {
        str(p.relative_to(Path.cwd())): digest(p)
        for p in [
            contract,
            DATA / "geometry.npz",
            DATA / "dev.npy",
            DATA / "train.npy",
            DATA / "hours.npy",
            HERE / "dependence_plan.json",
            Path(__file__).resolve(),
        ]
    }
    states = {}
    for key, ids in cfg["split"]["layouts"].items():
        if not key.endswith("_0.2"):
            continue
        assert set(ids) <= set(cfg["split"]["fit"])
        active = np.isfinite(z[pos[:, None], ids, 0])
        states[key] = geom["train"][ids], active
        for seed in SEEDS:
            file = ARCHIVE / f"control_{seed}_{key}.npz"
            err_file = file.with_name("e_" + file.stem + ".npy")
            for f in (file, err_file):
                inputs[str(f.relative_to(Path.cwd()))] = digest(f)
            with np.load(file) as pred:
                raw = pred["p"] - truth
                np.testing.assert_allclose(
                    raw, np.load(err_file), atol=3.1e-5, rtol=1e-6, equal_nan=True
                )
                e = raw.astype(float) / pred["s"]
                factors = pred["f"][:, :, 0].astype(float)
                assert (
                    np.isfinite(factors).all() and np.max((factors**2).sum(-1)) < 0.901
                )
                neural = (factors[:, a] * factors[:, b]).sum(-1)
                archive[key, seed] = e, neural
    assert len(states) == 3 and len(archive) == 6
    e = np.stack([v[0] for v in archive.values()])
    scale = np.sqrt(np.nanmean(e**2, axis=(0, 1, 2)))
    z0 = e / scale
    lag6 = float(np.clip(np.nanmean(z0[..., 0] * z0[..., 6]), 0.001, 0.999))
    u = z0[..., 0]
    rows = []
    all_best = {}
    for length, height in itertools.product(LENGTHS, VERTICAL):
        normal = np.zeros((3, 3))
        rhs = np.zeros(3)
        ss = 0.0
        n = 0
        for key, (g, mask) in states.items():
            base, cond = geometry(g, q, mask, a, b, length, height)
            for seed in SEEDS:
                errors, neural = archive[key, seed]
                x = errors[..., 0] / scale[0]
                y = x[:, a] * x[:, b]
                valid = np.isfinite(y)
                design = np.stack(
                    [neural[valid], np.broadcast_to(base, y.shape)[valid], cond[valid]],
                    axis=1,
                )
                normal += design.T @ design
                rhs += design.T @ y[valid]
                ss += np.sum(y[valid] ** 2)
                n += int(valid.sum())
        assert n == int(np.isfinite(u[..., a] * u[..., b]).sum())
        for family, which in FAMILIES.items():
            weights, diff = simplex(normal / n, rhs / n, which)
            row = dict(
                family=family,
                km=int(length),
                height=height,
                neural=float(weights[0]),
                stationary=float(weights[1]),
                conditioned=float(weights[2]),
                local=float(1 - weights.sum()),
                loss=ss / n + diff,
                gain=-diff,
                pairs=n,
            )
            rows.append(row)
            if family not in all_best or diff < -all_best[family]["gain"] - 1e-12:
                all_best[family] = row
    for key in ("shrink",):
        all_best[key]["km"] = None
        all_best[key]["height"] = None
    table(HERE / "kernel_grid.csv", pd.DataFrame(rows))
    report = dict(
        inputs=inputs,
        grid=digest(HERE / "kernel_grid.csv"),
        scale=scale.tolist(),
        temporal_6=lag6,
        temporal_1=lag6 ** (1 / 6),
        models=all_best,
        n_pairs=len(a),
        n_valid_sites=int(np.isfinite(truth[:, :, 0]).any(0).sum()),
    )
    dump(HERE / "dependence_fit.json", report)
    print("scale", scale, "lag 6", lag6)
    print(pd.DataFrame(all_best).transpose().to_string())


if __name__ == "__main__":
    learn()
