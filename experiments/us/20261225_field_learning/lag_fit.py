"""Fit a temporal innovation extension in 2019 and issue reference directions."""

import argparse
import io
from time import monotonic
import numpy as np
import pandas as pd
from domain import HERE, STORE, GF, read, dump, digest, table, immutable, inputs
from catalog import SEEDS, PRED
from dependence import DATA
from assess_law import fitted_ml
from innovations import examples, trajectory
from coherence_score import laws
from lag_law import FITS, MODELS, FAMILY, RADIUS, RIDGE, direction, lag_basis
from lag_law import projection, moments, fit_ball, scores

FIT = HERE / "lag_fit.json"
ISSUE = HERE / "lag_issued.json"
DELIVERY = STORE / "lag/direction.npz"
COLUMNS = ["nll", "log_scale", "quadratic"] + [f"factor{k}" for k in range(7)]


def weights():
    return np.asarray(fitted_ml()["field_ml"])


def training():
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    z = np.load(DATA / "train.npy", mmap_mode="r")[..., 0]
    ts = np.asarray(cfg["origins"]) - int(np.load(DATA / "hours.npy")[0])
    scale = np.array(read(HERE / "dependence_fit.json")["scale"])
    q, _, _, data = examples()
    A = lag_basis(q, weights())
    for key, (g, mask, members) in data.items():
        ids = cfg["split"]["layouts"][key]
        assert np.array_equal(np.isfinite(z[ts[:, None], ids]), mask)
        seeds = [
            d["seed"]
            for d in read(HERE / "development_replay.json")
            if d["layout"] == key
        ]
        assert tuple(seeds) == SEEDS
        history = z[(ts[:, None] + [-6, -3, 0])[:, :, None], ids]
        short = np.full((len(ts), 7, len(ids)), np.nan)
        short[:, [0, 3, 6]] = history
        u, _ = direction(g, np.arange(len(ts)) * 7 + 6, short.reshape(-1, len(ids)))
        _, S = laws(g, q, mask)
        xi = np.stack(members, axis=-1)
        jac = []
        for seed in SEEDS:
            with np.load(STORE / "development" / f"{seed}_{key}.npz") as d:
                L = np.linalg.cholesky(
                    trajectory(d["f"].astype(float), d["r"].astype(float))
                )
                jac.append(np.log(scale * d["s"] * np.diagonal(L, axis1=-2, axis2=-1)))
        jac = np.stack(jac, axis=-1)
        for i in range(len(ts)):
            m = np.isfinite(xi[i, :, -1, 0])
            assert np.array_equal(m, np.isfinite(xi[i, :, -1, 1]))
            v = xi[i, m].transpose(1, 0, 2)
            assert np.isfinite(v).all() and m.sum() >= 8
            yield S(i)[:, m][:, :, m], A[:, :, m][:, :, :, m], v, jac[i, m].mean(0), u[
                i
            ]


def fit():
    H, rhs = {}, {}
    n = 0
    start = monotonic()
    for S, A, xi, _, u in training():
        normal, b = moments(S, A, xi)
        for key in FITS:
            P = projection(key, u)
            H[key] = H.get(key, 0.0) + P.T @ normal @ P
            rhs[key] = rhs.get(key, 0.0) + b @ P
        n += 1
        if n % 90 == 0:
            print("fit", n, round(monotonic() - start, 2), flush=True)
    assert n == 540
    params = {}
    details = []
    for key in FITS:
        fits = []
        for k, (normal, b) in enumerate(zip(H[key] / n, rhs[key] / n)):
            sol, lam, gap, change = fit_ball(normal, b)
            fits.append(sol)
            unpack = dict(
                zip(
                    {
                        "even": ["eta"],
                        "odd": ["east", "north"],
                        "full": ["eta", "east", "north"],
                        "state": ["eta", "gamma"],
                    }[key],
                    sol,
                )
            )
            details.append(
                dict(
                    name=key,
                    first=k,
                    norm=np.linalg.norm(sol),
                    dual=lam,
                    kkt=gap,
                    objective_change=change,
                    **unpack,
                )
            )
        params[key] = np.stack(fits)
    result = []
    for S, A, xi, volume, u in training():
        result.append(scores(S, A, xi, volume, u, params))
        if len(result) % 90 == 0:
            print("evaluation", len(result), round(monotonic() - start, 2), flush=True)
    average = np.asarray(result).mean(axis=(0, 2))
    frame = pd.DataFrame(average, columns=COLUMNS)
    frame.insert(0, "name", MODELS)
    prev = pd.read_csv(HERE / "development_ml_field.csv")
    ref = prev[(prev.group == "network") & (prev.model == "field_ml")].iloc[0]
    gap = float(np.abs(average[0, :3] - ref[COLUMNS[:3]].values.astype(float)).max())
    assert gap < 2e-7
    np.testing.assert_allclose(average[:, 0], average[:, 3:].mean(1), atol=1e-11)
    np.testing.assert_allclose(average[:, 3], average[0, 3], atol=1e-11)
    table(HERE / "lag_coefficients.csv", pd.DataFrame(details))
    table(HERE / "development_lag.csv", frame)
    used = (
        "lag_law.py",
        "lag_fit.py",
        "lag_scores.py",
        "lag_plan.json",
        "likelihood_fit.json",
        "dependence_fit.json",
        "development_replay.json",
        "coherence_score.py",
        "innovations.py",
        "lag_coefficients.csv",
        "development_lag.csv",
    )
    dump(
        FIT,
        dict(
            parameters={k: v.tolist() for k, v in params.items()},
            bound=RADIUS,
            ridge=RIDGE,
            comparisons=FAMILY,
            panels=n,
            parent_gap=gap,
            inputs={k: digest(HERE / k) for k in used},
        ),
    )
    print(frame.round(7).to_string(index=False))


def coefficients():
    rec = read(FIT)
    for key, sha in rec["inputs"].items():
        assert digest(HERE / key) == sha
    assert rec["bound"] == RADIUS and rec["ridge"] == RIDGE
    assert tuple(rec["comparisons"]) == FAMILY and rec["panels"] == 540
    assert set(rec["parameters"]) == set(FITS)
    x = {k: np.asarray(v) for k, v in rec["parameters"].items()}
    for key, v in x.items():
        assert v.shape == (6, projection(key, np.ones(2) / 2).shape[1])
        assert np.max(np.linalg.norm(v, axis=1)) <= RADIUS + 1e-10
    return x


def forecast():
    sample = inputs()
    return direction(sample["g"], sample["ts"] - sample["start"], sample["z"])


def evidence(inventory=False):
    if inventory and not ISSUE.is_file():
        return dict(pending=[ISSUE.name])
    coefficients()
    item = read(ISSUE)
    assert digest(FIT) == item["fit"] and digest(DELIVERY) == item["packet"]
    assert digest(STORE / "references.npz") == item["inputs"]
    for seed in SEEDS:
        assert digest(PRED / f"continued_{seed}.npz") == item["seeds"][str(seed)]
    u, support = forecast()
    with np.load(DELIVERY) as d:
        np.testing.assert_array_equal(d["ts"], inputs()["ts"])
        np.testing.assert_array_equal(d["support"], support)
        np.testing.assert_allclose(d["u"], u, rtol=0, atol=1e-11)
        assert u.shape == (2676, 2) and np.linalg.norm(u, axis=1).max() <= 1 + 1e-12
    return dict(fit=digest(FIT), issued=digest(ISSUE))


def issue():
    coefficients()
    u, counts = forecast()
    buf = io.BytesIO()
    np.savez(buf, ts=inputs()["ts"], u=u, support=counts)
    immutable(DELIVERY, buf.getvalue())
    dump(
        ISSUE,
        dict(
            fit=digest(FIT),
            packet=digest(DELIVERY),
            inputs=digest(STORE / "references.npz"),
            lower=int(counts.min()),
            upper=int(counts.max()),
            empty=int((np.linalg.norm(u, axis=1) == 0).sum()),
            seeds={s: digest(PRED / f"continued_{s}.npz") for s in SEEDS},
        ),
    )
    print(evidence())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "issue"])
    if (STORE / "verification").exists() or (HERE / "evaluation_seal.json").exists():
        raise RuntimeError("Parameters and directions are fixed.")
    if p.parse_args().stage == "fit":
        fit()
    else:
        issue()
