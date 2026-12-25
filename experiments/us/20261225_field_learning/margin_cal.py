"""Gaussian location and scale calibration on masked reference histories only."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from domain import HERE, STORE, read, digest, table, dump, inputs
from margin_folds import SEEDS, HOME, REF, SOURCE, check, field
from thinning import arrays, open_plan

PENALTY = 0.0025
VARIANTS = {
    "scale": (False, False),
    "affine": (False, True),
    "scale_x": (True, False),
    "affine_x": (True, True),
}
PRED = STORE / "predicted"
RAW = HERE / "dependence_fit.json"
OUT = HERE / "margin_fit.json"
ISSUED = HERE / "margin_issued.json"


def design(gap, mu, s):
    assert gap.shape == (*mu.shape, 2) and (s > 0).all()
    d, h = gap[..., 0], gap[..., 1]
    m = np.maximum(mu, 0.0)
    assert (d >= 0).all()
    axes = [
        d / (d + 60.0),
        s / (s + 10.0),
        m / (m + 100.0),
        0.5 * (1 + np.tanh(h / 0.5)),
    ]
    weights = np.ones((*mu.shape, 1))
    for x in axes:
        high = weights * x[..., None]
        weights = np.stack([weights - high, high], -1).reshape(*mu.shape, -1)
    assert weights.min() >= -1e-14
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=2e-14, rtol=0)
    return weights


def objective(theta, B, z, shift, ridge=PENALTY):
    d = B.shape[1]
    assert len(theta) == d * (1 + int(shift))
    a = B @ theta[:d]
    if np.min(a) <= 0:
        raise ArithmeticError("Scale bound")
    h = a * z
    if shift:
        h -= B @ theta[d:]
    delta = theta.copy()
    delta[:d] -= 1
    val = (0.5 * h @ h - np.log(a).sum()) / len(z) + ridge * (delta @ delta) / d
    g = B.T @ (h * z - 1 / a)
    if shift:
        g = np.r_[g, -B.T @ h]
    return val, g / len(z) + 2 * ridge * delta / d


def fit(z, basis, name):
    flex, add = VARIANTS[name]
    B = basis if flex else np.ones((len(z), 1))
    d = B.shape[1]
    x0 = np.r_[np.ones(d), np.zeros(int(add) * d)]
    bounds = np.asarray([(0.4, 2.5)] * d + [(-1.0, 1.0)] * (d * int(add)))
    out = minimize(
        objective,
        x0,
        args=(B, z, add),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=dict(maxiter=800, gtol=1e-11, ftol=1.0e-15, maxcor=25, maxls=50),
    )
    x = out.x
    val, g = objective(x, B, z, add)
    linear = np.where(g > 0, bounds[:, 0], bounds[:, 1])
    gap = g @ (x - linear)
    if gap < -1e-9 or gap > 1.0e-5 or val > objective(x0, B, z, add)[0] + 1.0e-8:
        raise ValueError((name, gap, out.message))
    raw = objective(x, B, z, add, ridge=0.0)[0]
    a = x[:d]
    b = x[d:] if add else np.zeros_like(a)
    return dict(
        inverse=a.tolist(),
        shift=b.tolist(),
        risk=raw,
        penalized=val,
        gap_nats=gap,
        iterations=int(out.nit),
        gradient=float(np.max(abs(x - np.clip(x - g, *bounds.T)))),
        bound=int(np.sum(np.isclose(x, bounds[:, 0]) | np.isclose(x, bounds[:, 1]))),
        success=bool(out.success),
    )


def transform(mu, sd, B, fit):
    x = np.asarray(fit["inverse"])
    v = np.asarray(fit["shift"])
    b = B if len(x) > 1 else np.ones((*mu.shape, 1))
    a = b @ x
    d = b @ v
    assert np.all((a >= 0.4 - 1e-12) & (a <= 2.5 + 1e-12)) and abs(d).max() <= 1 + 1e-12
    return mu + sd * d / a, sd / a


def run_fit():
    open_plan()
    source = check()
    scales = np.array(read(RAW)["scale"])
    empirical = []
    models = []
    with np.load(REF) as f:
        truth = f["y"]
        gap = f["gap"]
        loc = f["p"].astype(float)
        sd = f["s"].astype(float) * scales
    for k in range(7):
        y = truth[..., k]
        valid = np.isfinite(y) & (np.isfinite(y).sum(0) >= 60)
        assert valid.sum() == source["records"][k]
        y = np.tile(y[valid], 2)
        mu = loc[..., k][:, valid].ravel()
        s = sd[..., k][:, valid].ravel()
        h = np.tile(gap[valid], (2, 1))
        assert np.isfinite(h).all() and np.isfinite(mu + s).all()
        z = (y - mu) / s
        B = design(h, mu, s)
        result = {m: fit(z, B, m) for m in VARIANTS}
        base = 0.5 * (z @ z) / len(z)
        assert result["scale_x"]["penalized"] <= result["scale"]["penalized"] + 1.0e-7
        assert (
            result["affine_x"]["penalized"]
            <= min(result[key]["penalized"] for key in ("affine", "scale_x")) + 1e-7
        )
        for name in ["original", *result]:
            if name == "original":
                model = dict(
                    risk=base,
                    penalized=base,
                    bound=0,
                    gradient=0,
                    gap_nats=0,
                    iterations=0,
                )
                p, u = mu, s
            else:
                model = result[name]
                p, u = transform(mu, s, B, model)
            zz = (y - p) / u
            risk = (0.5 * zz**2 + np.log(u / s)).mean()
            np.testing.assert_allclose(risk, model["risk"], rtol=0, atol=2e-10)
            empirical.append(
                dict(
                    lead=k,
                    model=name,
                    sites=source["sites"][k],
                    pairs=valid.sum(),
                    zmean=zz.mean(),
                    zrms=np.sqrt(np.mean(zz**2)),
                    rmse=np.sqrt(np.mean((p - y) ** 2)),
                    nll=np.mean(np.log(u) + 0.5 * zz**2 + 0.5 * np.log(2 * np.pi)),
                    change=risk - base,
                    cover90=(abs(zz) <= 1.6448536269514722).mean(),
                    width90=np.mean(u) * 2 * 1.6448536269514722,
                    **{
                        c: model[c]
                        for c in ("bound", "gradient", "gap_nats", "iterations")
                    },
                )
            )
        print(
            "lead", k, len(y), max(v["gap_nats"] for v in result.values()), flush=True
        )
        models.append(result)
    table(HERE / "margin_development.csv", pd.DataFrame(empirical))
    dump(
        OUT,
        dict(
            source=digest(SOURCE),
            checks=digest(HERE / "margin_development.csv"),
            code=digest(Path(__file__)),
            models=models,
            ridge=PENALTY,
        ),
    )


def apply(mu, sd, meta, models):
    result = {}
    for name in VARIANTS:
        result["mu_" + name] = np.empty_like(mu, dtype=float)
        result["sd_" + name] = np.empty_like(sd, dtype=float)
    for k in range(7):
        p = mu[..., k]
        s = sd[..., k]
        B = design(meta, p, s)
        for name in VARIANTS:
            a, b = transform(p, s, B, models[k][name])
            result["mu_" + name][..., k] = a
            result["sd_" + name][..., k] = b
            if not name.startswith("affine"):
                np.testing.assert_array_equal(a, p)
    return result


def issue():
    open_plan()
    check()
    model = read(OUT)
    assert model["code"] == digest(Path(__file__)) and model["source"] == digest(SOURCE)
    data = inputs()
    record = dict(
        fit=digest(OUT), reference=digest(STORE / "references.npz"), members={}
    )
    m = field(data)
    scales = np.array(read(RAW)["scale"])
    idx = np.arange(0, 150, 4)
    reduced = field(dict(data, q=data["q"][idx]))
    np.testing.assert_allclose(m[:, idx], reduced, rtol=0, atol=1e-12)
    for seed in SEEDS:
        name = PRED / f"continued_{seed}.npz"
        key = digest(name)
        assert key == read(name.with_suffix(".json"))["data"]
        with np.load(name) as f:
            mu = f["p"].astype(float)
            s = f["s"].astype(float) * scales
        val = apply(mu, s, m, model["models"])
        tiny = apply(mu[:, idx], s[:, idx], reduced, model["models"])
        err = max(float(abs(val[k][:, idx] - v).max()) for k, v in tiny.items())
        assert err < 1.0e-10
        dest = HOME / f"adapted_{seed}.npz"
        h = arrays(dest, **val)
        record["members"][str(seed)] = dict(original=key, data=h, restriction=err)
        print("issue", seed, key[:12], h[:12], err, flush=True)
    dump(ISSUED, record)


def evidence(inventory=False):
    if inventory and not ISSUED.is_file():
        return dict(pending=ISSUED.name)
    check()
    info = read(ISSUED)
    fitted = read(OUT)
    assert digest(OUT) == info["fit"] and info["reference"] == digest(
        STORE / "references.npz"
    )
    assert digest(Path(__file__)) == fitted["code"] and fitted["source"] == digest(
        SOURCE
    )
    assert fitted["checks"] == digest(HERE / "margin_development.csv")
    for group in fitted["models"]:
        assert set(group) == set(VARIANTS)
        for row in group.values():
            assert row["gap_nats"] < 1e-5 and row["gradient"] < 1e-5
    scales = np.array(read(RAW)["scale"])
    for seed in SEEDS:
        key = info["members"][str(seed)]
        name = PRED / f"continued_{seed}.npz"
        path = HOME / f"adapted_{seed}.npz"
        assert digest(name) == key["original"] and digest(path) == key["data"]
        with np.load(path) as a, np.load(name) as b:
            mu = b["p"].astype(float)
            sd = b["s"].astype(float) * scales
            assert set(a.files) == {p + s for p in ("mu_", "sd_") for s in VARIANTS}
            for m in VARIANTS:
                v, u = a["mu_" + m], a["sd_" + m]
                assert (
                    v.shape == u.shape == mu.shape
                    and np.isfinite(v + u).all()
                    and u.min() > 0
                )
                r = sd / u
                assert np.min(r) > 0.4 - 1e-10 and np.max(r) < 2.5 + 1e-10
                assert (np.abs(v - mu) / u).max() < 1 + 1e-10
                if m.startswith("scale"):
                    np.testing.assert_array_equal(v, mu)
    return dict(folds=digest(SOURCE), fit=digest(OUT), issued=digest(ISSUED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "issue", "check"])
    tok = parser.parse_args().phase
    if tok == "fit":
        run_fit()
    if tok == "issue":
        issue()
    if tok == "check":
        print(evidence())
