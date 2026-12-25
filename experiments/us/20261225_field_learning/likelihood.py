"""Estimate nonnegative kernel weights by the complete-field log score.

Everything used by fit() is from the 2019 development replay. At evaluation
time only atoms(), combine() and a fixed fit are needed. No refit per issue.
"""

import argparse
from time import monotonic

import numpy as np
import pandas as pd
from scipy.linalg.lapack import dpotrf, dpotri, dpotrs
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from dependence import kernel, conditional
from domain import HERE, dump, digest, table
from innovations import examples

BASIS = ("s30", "s75", "s150", "h75", "c150", "ch150", "s1500", "constant")
PANEL = {
    "local_ml": (0, 1, 2, 3),
    "support_ml": (0, 1, 2, 3, 4, 5),
    "broad_ml": (0, 1, 2, 3, 6, 7),
    "field_ml": tuple(range(8)),
}
BOUND = 0.99


def matrices(g, q):
    specs = [(30, None), (75, None), (150, None), (75, 2.5), (150, 2.5), (1500, None)]
    return {s: (kernel(q, q, *s), kernel(q, g, *s), kernel(g, g, *s)) for s in specs}


def atoms(mats, valid):
    """Static, conditioned and wide correlations, ordered as in BASIS."""
    noheight = mats[(150, None)]
    height = mats[(150, 2.5)]
    return np.stack(
        [
            mats[(30, None)][0],
            mats[(75, None)][0],
            noheight[0],
            mats[(75, 2.5)][0],
            conditional(*noheight, valid),
            conditional(*height, valid),
            mats[(1500, None)][0],
            np.ones_like(noheight[0]),
        ]
    )


def combine(kernels, fitted):
    """All four families. Enforce the lower bound on local white noise."""
    n = kernels.shape[-1]
    weights = np.stack([fitted[name] for name in PANEL])
    if weights.min() < 0 or weights.sum(-1).max() > BOUND + 1e-9:
        raise ValueError("Outside the positive definite parameter space.")
    off = kernels.copy()
    off[:, np.arange(n), np.arange(n)] = 0
    result = (weights @ off.reshape(len(BASIS), -1)).reshape(len(PANEL), 7, n, n)
    result[:, :, np.arange(n), np.arange(n)] = 1
    return dict(zip(PANEL, result))


def batches(q, data):
    """One design and two whitened target columns per issue and layout."""
    for key, (g, active, seeds) in data.items():
        g = g.astype(float)
        mats = matrices(g, q)
        zs = np.stack(seeds, axis=-1)
        for i, mask in enumerate(active):
            valid = np.isfinite(zs[i, :, -1, 0])
            assert np.array_equal(valid, np.isfinite(zs[i, :, -1, 1]))
            z = zs[i, valid]
            assert z.shape[1:] == (7, 2) and np.isfinite(z).all() and len(z) >= 8
            arr = atoms(mats, mask)[:, valid][:, :, valid]
            n = len(z)
            arr[:, np.arange(n), np.arange(n)] = 0
            yield np.ascontiguousarray(arr.reshape(len(BASIS), -1)), z


def objective(param, dataset, lead, which):
    """Value and exact gradient, omitting the unchanged Gaussian terms."""
    p = np.zeros(len(BASIS))
    ix = list(which)
    p[ix] = param
    risk, grad = 0.0, np.zeros_like(p)
    for design, packet in dataset:
        b = packet[:, lead]
        n, reps = b.shape
        cov = (p @ design).reshape(n, n)
        np.fill_diagonal(cov, 1)
        # Column-major LAPACK sees an upper Cholesky factor of the symmetric matrix.
        c, err = dpotrf(cov.T, lower=False, clean=False, overwrite_a=True)
        if err:
            raise ArithmeticError("Cholesky failure")
        v, flag = dpotrs(c, b, lower=False, overwrite_b=False)
        if flag:
            raise ArithmeticError("Solve failure")
        risk += (np.log(c.diagonal()).sum() + 0.5 * (v * b).sum() / reps) / n
        inv, flag = dpotri(c, lower=False, overwrite_c=True)
        if flag:
            raise ArithmeticError("Inverse failure")
        # K_j - I has zero diagonal. The lower triangle of dpotri can
        # retain workspace, so mirror only the stored upper triangle.
        top = np.triu(inv, 1)
        delta = top + top.T - v @ v.T / reps
        grad += design @ delta.ravel() / (2 * n)
    return risk / len(dataset), grad[ix] / len(dataset)


def optimize(dataset, lead, family, start):
    ix = PANEL[family]
    x0 = np.full(len(ix), 0.6 / len(ix))
    if start:
        x0.fill(0)
        x0[ix.index(1)] = 0.65
        x0[ix.index(7)] = 0.15
    result = minimize(
        objective,
        x0,
        args=(dataset, lead, ix),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, BOUND)] * len(ix),
        constraints={
            "type": "ineq",
            "fun": lambda x: BOUND - x.sum(),
            "jac": lambda x: -np.ones_like(x),
        },
        options={"maxiter": 150, "ftol": 5e-11},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    x = result.x.clip(0)
    if x.sum() > BOUND:
        x *= BOUND / x.sum()
    obj, gradient = objective(x, dataset, lead, ix)
    gap = gradient @ x - BOUND * min(gradient.min(), 0)
    if gap > 0.0001:
        raise ArithmeticError(f"Projected optimality gap {gap}")
    vector = np.zeros(len(BASIS))
    vector[list(ix)] = x
    return dict(
        lead=lead,
        family=family,
        start=start,
        iterations=int(result.nit),
        objective=float(obj),
        directional_gap=float(gap),
        identity=float(1 - vector.sum()),
        **dict(zip(BASIS, vector.tolist())),
    )


def diagnose(q, data):
    x = np.concatenate([np.stack(v[2]) for v in data.values()], axis=0).reshape(
        -1, len(q), 7
    )
    dist = cdist(q[:, :2], q[:, :2]) * 1000
    valid = np.isfinite(x).astype(float).transpose(2, 1, 0)
    x0 = np.nan_to_num(x).transpose(2, 1, 0)
    cov = x0 @ x0.transpose(0, 2, 1)
    count = valid @ valid.transpose(0, 2, 1)
    rows = []
    breaks = (0, 25, 50, 100, 150, 300, 600, 1000, 3000)
    for lo, hi in zip(breaks, breaks[1:]):
        ix = np.triu((dist > lo) & (dist <= hi), 1)
        m = count[:, ix].sum(1)
        prod = cov[:, ix].sum(1) / m
        for k in range(7):
            rows.append(
                dict(lead=k, lo_km=lo, hi_km=hi, pairs=int(m[k]), product=prod[k])
            )
    table(HERE / "development_innovations.csv", pd.DataFrame(rows))


def check(dataset):
    x = np.array([0.1, 0.09, 0.07, 0.18, 0.13, 0.1, 0.02, 0.07])
    ix = PANEL["field_ml"]
    risk, grad = objective(x, dataset, 4, ix)
    direct = []
    for design, packet in dataset:
        z = packet[:, 4]
        matrix = np.eye(len(z)) + (x @ design).reshape(len(z), len(z))
        logdet = np.linalg.slogdet(matrix)[1]
        mass = (np.linalg.solve(matrix, z) * z).sum() / z.shape[1]
        direct.append((logdet + mass) / (2 * len(z)))
    np.testing.assert_allclose(np.mean(direct), risk, atol=1e-10, rtol=1e-10)
    numeric = []
    for eps in np.eye(len(x)) * 1e-5:
        a, b = [objective(x + t * eps, dataset, 4, ix)[0] for t in (-1, 1)]
        numeric.append((b - a) / 2e-5)
    np.testing.assert_allclose(numeric, grad, atol=1e-7, rtol=1e-6)
    return float(np.max(abs(numeric - grad)))


def fit(smoke):
    q, _, _, data = examples()
    diagnose(q, data)
    start = monotonic()
    panel = []
    for entry in batches(q, data):
        panel.append(entry)
        if smoke and len(panel) == 5:
            break
    gap = check(panel[:5])
    print("check", len(panel), gap, flush=True)
    models = {k: [] for k in PANEL}
    detail = []
    for lead in range(1 if smoke else 7):
        for fam in PANEL:
            options = [
                optimize(panel, lead, fam, i) for i in range(1 + (fam == "field_ml"))
            ]
            best = min(options, key=lambda a: a["objective"])
            models[fam].append([best[k] for k in BASIS])
            detail.extend(options)
            print(
                lead,
                fam,
                round(best["objective"], 7),
                np.round(models[fam][-1], 3),
                round(monotonic() - start, 2),
                flush=True,
            )
    if smoke:
        return
    assert len(panel) == 540
    table(HERE / "likelihood_weights.csv", pd.DataFrame(detail))
    files = [
        "dependence_fit.json",
        "development_replay.json",
        "likelihood_plan.json",
        "likelihood.py",
        "innovations.py",
        "dependence.py",
        "likelihood_weights.csv",
        "development_field.csv",
        "development_innovations.csv",
    ]
    dump(
        HERE / "likelihood_fit.json",
        dict(
            models=models,
            basis=BASIS,
            panels=len(panel),
            derivative_gap=gap,
            inputs={p: digest(HERE / p) for p in files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    fit(parser.parse_args().smoke)
