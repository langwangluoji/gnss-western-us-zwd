"""Western 2019 fit for all pairs of temporal innovations."""

import argparse
import io
from time import monotonic

import numpy as np
import pandas as pd

from domain import HERE, STORE, GF, read, table, digest, dump, immutable, inputs
from dependence import DATA
from catalog import SEEDS
from lag_fit import coefficients, weights, DELIVERY
from lag_fit import evidence as lag_evidence
from lag_law import projection, fit_ball
from innovations import examples, trajectory
from assess_law import permutation
from coherence_score import laws
from spectral import FITS, FAMILY, ADJ, PAIR, EPS, RIDGE, LAMBDA, basis, moments
from spectral import solve, lift, certificate, layout

FIT = HERE / "spectral_fit.json"
ISSUE = HERE / "spectral_issued.json"
EXT = STORE / "lag/spectral.npz"


def cases():
    """Use the 2019 innovations and the same direction inputs as lag_fit."""
    from lag_law import direction

    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    z = np.load(DATA / "train.npy", mmap_mode="r")[..., 0]
    ts = np.asarray(cfg["origins"]) - int(np.load(DATA / "hours.npy")[0])
    scale = np.array(read(HERE / "dependence_fit.json")["scale"])
    q, _, _, data = examples()
    full = basis(q, weights())
    for key, (g, mask, members) in data.items():
        ids = cfg["split"]["layouts"][key]
        ix = ts[:, None] + [-6, -3, 0]
        short = np.full((len(ts), 7, len(ids)), np.nan)
        short[:, [0, 3, 6]] = z[ix[:, :, None], ids]
        u, _ = direction(g, np.arange(len(ts)) * 7 + 6, short.reshape(-1, len(ids)))
        _, S = laws(g, q, mask)
        xi = np.stack(members, axis=-1)
        volume = []
        for seed in SEEDS:
            with np.load(STORE / "development" / f"{seed}_{key}.npz") as d:
                L = np.linalg.cholesky(
                    trajectory(d["f"].astype(float), d["r"].astype(float))
                )
                volume.append(
                    np.log(d["s"] * scale * np.diagonal(L, axis1=-2, axis2=-1))
                )
        jac = np.stack(volume, axis=-1)
        for i in range(len(ts)):
            keep = np.isfinite(xi[i, :, -1, 0])
            assert np.array_equal(keep, np.isfinite(xi[i, :, -1, 1]))
            v = xi[i, keep].transpose(1, 0, 2)
            assert np.isfinite(v).all() and keep.sum() >= 8
            sub = full[:, :, keep][:, :, :, keep]
            yield S(i)[:, keep][:, :, keep], sub, v, jac[i, keep].mean(0), u[i]


def accumulate():
    normal, rhs = {}, {}
    start = monotonic()
    count = 0
    for S, A, z, _, u in cases():
        H, b = moments(S, A, z)
        for name in FITS:
            P = projection("full" if name == "adjacent" else name, u)
            normal[name] = normal.get(name, 0.0) + P.T @ H @ P
            rhs[name] = rhs.get(name, 0.0) + b @ P
        count += 1
        if count % 90 == 0:
            print("moments", count, round(monotonic() - start, 2), flush=True)
    assert count == 540
    rows = {name: (normal[name] / count, rhs[name] / count) for name in FITS}
    # The radial and two odd terms for neighbouring times must recover
    # the earlier independently computed constrained estimates.
    earlier = coefficients()
    for name in ("even", "full", "state"):
        H, b = rows[name]
        fits = [fit_ball(a, c)[0] for a, c in zip(H[ADJ], b[ADJ])]
        np.testing.assert_allclose(fits, earlier[name], atol=2e-10, rtol=1e-10)
    return rows


def fit():
    systems = accumulate()
    params = {}
    opt = {}
    rows = []
    for name in FITS:
        x, report = solve(*systems[name], name)
        params[name] = x.tolist()
        opt[name] = report
        print(name, report, flush=True)
        for j, (i, k) in enumerate(PAIR):
            if name == "adjacent" and not ADJ[j]:
                continue
            eta, bx, by = lift(x, name)[j]
            extra = {"gamma": bx} if name == "state" else {"beta_x": bx, "beta_y": by}
            rows.append(dict(name=name, first=i, second=k, eta=eta, **extra))
    table(HERE / "spectral_coefficients.csv", pd.DataFrame(rows))
    source = (
        "spectral_plan.json",
        "spectral.py",
        "spectral_fit.py",
        "spectral_scores.py",
        "lag_fit.json",
        "lag_issued.json",
        "lag_law.py",
        "likelihood_fit.json",
        "spectral_coefficients.csv",
    )
    dump(
        FIT,
        dict(
            inputs={k: digest(HERE / k) for k in source},
            family=FAMILY,
            min_slack=EPS,
            barrier=LAMBDA,
            ridge=RIDGE,
            diagnostics=opt,
            coefficients=params,
        ),
    )


def parameters():
    record = read(FIT)
    assert record["min_slack"] == EPS and record["barrier"] == LAMBDA
    assert record["ridge"] == RIDGE and tuple(record["family"]) == FAMILY
    for name, sha in record["inputs"].items():
        assert sha == digest(HERE / name)
    assert tuple(record["coefficients"].keys()) == tuple(sorted(FITS))
    x = {k: np.asarray(v) for k, v in record["coefficients"].items()}
    for key, arr in x.items():
        rows, d = layout(key)
        assert arr.shape == (len(rows), d)
        assert np.linalg.eigvalsh(certificate(lift(arr, key)))[0] >= EPS - 1e-9
        assert record["diagnostics"][key]["gap"] < 5e-7
    return x


def evidence(inventory=False):
    if inventory and not ISSUE.is_file():
        return dict(pending=[ISSUE.name])
    item = read(ISSUE)
    assert digest(FIT) == item["fit"] and digest(EXT) == item["issued"]
    assert digest(HERE / "development_spectral.csv") == item["development"]
    assert lag_evidence() == item["direction"]
    sample = inputs()
    x = parameters()
    with np.load(EXT) as d:
        for k, v in x.items():
            np.testing.assert_array_equal(d[k], v)
        np.testing.assert_array_equal(d["ts"], sample["ts"])
        np.testing.assert_array_equal(d["shuffle"], permutation(sample["ts"]))
        with np.load(DELIVERY) as orig:
            np.testing.assert_array_equal(d["u"], orig["u"])
        np.testing.assert_array_equal(d["ball"], coefficients()["full"])
    return dict(fit=digest(FIT), issue=digest(ISSUE))


def issue():
    from spectral_scores import development

    x = parameters()
    ball = coefficients()["full"]
    development(x, ball, cases())
    ts = inputs()["ts"]
    perm = permutation(ts)
    with np.load(DELIVERY) as d:
        u = d["u"]
    buf = io.BytesIO()
    np.savez(buf, ts=ts, shuffle=perm, u=u, ball=ball, **x)
    immutable(EXT, buf.getvalue())
    dump(
        ISSUE,
        dict(
            fit=digest(FIT),
            issued=digest(EXT),
            direction=lag_evidence(),
            development=digest(HERE / "development_spectral.csv"),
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
