"""Fit three bounded share models to the 2019 trajectories. No new stations."""

from time import monotonic
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from domain import HERE, STORE, read, digest, dump, table
from innovations import examples, trajectory
from likelihood import matrices, atoms
from coherence import (
    objective,
    FEATURES,
    FIT,
    RIDGE,
    COVARIATES,
    anchor,
    support,
    design,
)


def packets(weights, limit=None):
    q, _, _, setups = examples()
    records = read(HERE / "development_replay.json")
    calibration = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    n = 0
    for name, (g, active, resid) in setups.items():
        m = matrices(g.astype(float), q)
        distance = support(g, q, active)
        predictors = []
        for entry in records:
            if entry["layout"] != name:
                continue
            f = STORE / "development" / f"{entry['seed']}_{name}.npz"
            assert digest(f) == entry["data"]
            with np.load(f) as a:
                s = a["s"].astype(float) * calibration
                L = np.linalg.cholesky(
                    trajectory(a["f"].astype(float), a["r"].astype(float))
                )
                predictors.append(
                    design(distance, s * np.diagonal(L, axis1=-2, axis2=-1))
                )
        assert len(predictors) == len(resid) == 2
        for i, ok in enumerate(active):
            valid = np.isfinite(resid[0][i]).all(axis=-1)
            np.testing.assert_array_equal(valid, np.isfinite(resid[1][i]).all(axis=-1))
            assert valid.sum() >= 8
            a = atoms(m, ok)[:, valid][:, :, valid]
            S = (weights @ a.reshape(len(weights[0]), -1)).reshape(
                7, valid.sum(), valid.sum()
            )
            k = np.arange(valid.sum())
            S[:, k, k] = 1
            yield (
                S,
                [
                    (x[i, valid].copy(), z[i, valid].copy())
                    for x, z in zip(predictors, resid)
                ],
            )
            n += 1
            if limit and n >= limit:
                return


def check(rows, b):
    theta = np.array([0.19, -0.31, 0.02, 1.04])
    eps = 2.0e-5
    err = 0.0
    for k in (0, 2, 6):
        args = (rows, b[k], k, range(4))
        _, grad = objective(theta, *args)
        diff = np.array(
            [
                (objective(theta + v, *args)[0] - objective(theta - v, *args)[0])
                / (2 * eps)
                for v in np.eye(4) * eps
            ]
        )
        gap = float(np.max(abs(diff - grad)))
        assert gap < 1e-7, gap
        err = max(gap, err)
    return err


def fit(smoke=False):
    tic = monotonic()
    weights, b = anchor()
    rows = list(packets(weights, 5 if smoke else None))
    error = check(rows[:5], b)
    print("Derivative gap", error, len(rows), flush=True)
    if smoke:
        return
    assert len(rows) == 540
    ref = pd.read_csv(HERE / "likelihood_weights.csv")
    models = {name: [] for name in FEATURES}
    detail = []
    for k in range(7):
        base = objective(np.zeros(4), rows, b[k], k, range(4))[0]
        expected = ref[(ref.family == "field_ml") & (ref.lead == k)].objective.min()
        np.testing.assert_allclose(expected, base, rtol=1e-8, atol=1e-8)
        for name, columns in FEATURES.items():
            options = []
            for start in range(1 + int(name == "combined")):
                x0 = np.zeros(len(columns))
                x0[-1] = start
                result = minimize(
                    objective,
                    x0,
                    args=(rows, b[k], k, columns),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(-4.0, 4.0)] * len(columns),
                    options=dict(maxiter=100, ftol=1.0e-12, gtol=3.0e-8, maxls=35),
                )
                theta = np.zeros(4)
                theta[list(columns)] = result.x
                proj = float(
                    np.max(np.abs(result.x - np.clip(result.x - result.jac, -4, 4)))
                )
                assert (
                    result.success and proj < 1.0e-5 and result.fun <= base + 1.0e-8
                ), (k, name, result)
                record = dict(
                    lead=k,
                    model=name,
                    start=start,
                    iterations=int(result.nit),
                    projected=proj,
                    parent=base,
                    penalized=float(result.fun),
                    score=float(result.fun - RIDGE * (theta @ theta)),
                    **dict(zip(COVARIATES, theta)),
                )
                options.append((record, theta.tolist()))
                detail.append(record)
            best, v = min(options, key=lambda pair: pair[0]["penalized"])
            models[name].append(v)
            print(
                k,
                name,
                round(best["score"] - base, 6),
                np.round(v, 3),
                round(monotonic() - tic, 2),
                flush=True,
            )
    table(HERE / "coherence_weights.csv", pd.DataFrame(detail))
    files = (
        "coherence_plan.json",
        "coherence_fit.py",
        "coherence.py",
        "coherence_weights.csv",
        "likelihood_fit.json",
        "likelihood.py",
        "dependence_fit.json",
        "dependence.py",
        "innovations.py",
        "development_replay.json",
    )
    dump(
        FIT,
        dict(
            models=models,
            shares=b.tolist(),
            gradient=error,
            penalty=RIDGE,
            panels=len(rows),
            features=COVARIATES,
            inputs={p: digest(HERE / p) for p in files},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    fit(parser.parse_args().smoke)
