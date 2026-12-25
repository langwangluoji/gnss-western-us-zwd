"""Radial Gaussian scale mixtures with the same mean and covariance."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, betaln, stdtr, stdtrit, ndtr, ndtri

from domain import HERE, GF, STORE, read, digest, dump
from dependence import DATA
from assess_law import BASE, combined
from law_intervals import crps


def nll(quad, d, nu):
    """Log loss per coordinate excluding log |Sigma|/(2d). quad is squared distance/d."""
    if np.isinf(nu):
        return 0.5 * (np.log(2 * np.pi) + quad)
    if nu <= 2:
        raise ValueError("The marginal variance must be finite")
    return (
        (gammaln(nu / 2) - gammaln(0.5 * (nu + d))) / d
        + 0.5 * np.log(np.pi * (nu - 2))
        + 0.5 * (1 + nu / d) * np.log1p(quad * d / (nu - 2))
    )


def standard(nu):
    return 1.0 if np.isinf(nu) else np.sqrt((nu - 2.0) / nu)


def cdf(z, nu):
    return ndtr(z) if np.isinf(nu) else stdtr(nu, z / standard(nu))


def quantile(probability, nu):
    return (
        ndtri(probability) if np.isinf(nu) else standard(nu) * stdtrit(nu, probability)
    )


def crps_student(error, sd, nu):
    if np.isinf(nu):
        return crps(error, sd)
    scale = sd * standard(nu)
    x = error / scale
    pdf = np.exp(
        -0.5 * (nu + 1) * np.log1p(x * x / nu) - 0.5 * np.log(nu) - betaln(0.5, nu / 2)
    )
    offset = (
        2
        * np.sqrt(nu)
        / (nu - 1)
        * np.exp(betaln(0.5, nu - 0.5) - 2 * betaln(0.5, nu / 2))
    )
    return scale * (
        x * (2 * stdtr(nu, x) - 1) + 2 * pdf * (nu + x * x) / (nu - 1) - offset
    )


def estimate(quad, d):
    assert np.all(quad >= 0) and np.all(np.isfinite(quad))

    # Store the part that changes with degrees of freedom.
    def cost(log_excess):
        return float(np.mean(nll(quad, d, 2 + np.exp(log_excess))))

    x = np.linspace(np.log(0.05), np.log(9998), 41)
    grid = np.array([cost(v) for v in x])
    choices = [(grid[0], x[0]), (grid[-1], x[-1])]
    for k in range(1, len(grid) - 1):
        if grid[k] <= min(grid[k - 1], grid[k + 1]):
            opt = minimize_scalar(
                cost,
                bounds=(x[k - 1], x[k + 1]),
                method="bounded",
                options={"xatol": 1.0e-7},
            )
            assert opt.success
            choices.append((float(opt.fun), float(opt.x)))
    loss, z = min(choices)
    gaussian = float(np.mean(nll(quad, d, np.inf)))
    assert loss <= grid.min() + 1.0e-8
    return dict(
        nu=float(2 + np.exp(z)),
        loss=loss,
        gaussian=gaussian,
        gain=gaussian - loss,
        n=len(quad),
        grid=grid.tolist(),
    )


def fit():
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    times = np.array(cfg["origins"])
    assert times.min() >= 429528 and times.max() + 6 < 438288
    pos = times - int(np.load(DATA / "hours.npy")[0])
    truth = np.load(DATA / "dev.npy", mmap_mode="r")[
        pos[:, None] + np.arange(7), :, 0
    ].transpose(0, 2, 1)
    rows = read(HERE / "development_replay.json")
    errors = []
    ids = []
    for r in rows:
        file = STORE / "development" / f"{r['seed']}_{r['layout']}.npz"
        assert digest(file) == r["data"]
        ids.append(f"{r['layout']}_{r['seed']}")
        with np.load(file) as p:
            z = (truth.astype(float) - p["p"]) / (p["s"] * np.asarray(BASE["scale"]))
        errors.append(z[np.isfinite(z)] ** 2)
    source = STORE / "development_scores_ml"
    frames, _ = combined(source, ids)
    frame = frames[(frames.model == "field_ml") & (frames.group == "network")]
    assert len(frame) == 1080
    d = 7 * frame.sites.values
    q = frame.quadratic.values
    np.testing.assert_allclose(
        frame.nll, nll(q, d, np.inf) + frame.log_scale, atol=2.0e-10
    )
    check = pd.read_csv(HERE / "development_ml_field.csv").set_index("model")
    np.testing.assert_allclose(
        frame.nll.mean(), check.loc["field_ml", "nll"], atol=2.0e-10
    )
    marginal = estimate(np.concatenate(errors), 1)
    panel = estimate(q, d)
    record = dict(
        marginal=marginal,
        panel=panel,
        subjects={
            k: digest(HERE / k)
            for k in [
                "tails.py",
                "tails_plan.json",
                "development_replay.json",
                "dependence_fit.json",
                "likelihood_fit.json",
                "development_ml_field.csv",
            ]
        },
        dev_files={name: digest(source / f"{name}_field.csv") for name in ids},
    )
    dump(HERE / "tails_fit.json", record)
    for row in (marginal, panel):
        print({k: v for k, v in row.items() if k != "grid"})


def parameters():
    fit = read(HERE / "tails_fit.json")
    for name, value in fit["subjects"].items():
        assert digest(HERE / name) == value
    return dict(
        gaussian=np.inf,
        student_site=fit["marginal"]["nu"],
        student_field=fit["panel"]["nu"],
    )


if __name__ == "__main__":
    fit()
