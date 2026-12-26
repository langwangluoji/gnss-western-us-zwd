"""Fit directional coefficients to the original 2019 innovations only.

Run 'fit' before 'issue'. 'check' performs no writes. The further-location
measurement arrays remain outside both the model and these procedures.
"""

import argparse
import io
from time import monotonic

import numpy as np
import pandas as pd

from domain import HERE, STORE, GF, digest, read, dump, table, immutable, inputs
from catalog import SEEDS
from dependence import DATA
from innovations import examples, trajectory
from coherence_score import laws
from lag_fit import weights
from lag_law import direction
import spectral as spec
import spectral_fit as old
import local_direction as loc
import local_direction_input as prior

FIT = HERE / "local_direction_fit.json"
DEV = HERE / "local_direction_development.csv"
PARAMETERS = HERE / "local_direction_coefficients.csv"
ISSUE = HERE / "local_direction_issued.json"
DEST = STORE / "local_direction/forecast.npz"


def first_inputs():
    names = (
        "local_direction_plan.json",
        "local_direction.py",
        "local_direction_fit.py",
        "local_direction_scores.py",
        "local_direction_input.py",
        "local_direction_inputs.json",
        "spectral.py",
        "spectral_fit.py",
        "spectral_scores.py",
        "spectral_fit.json",
        "development_spectral.csv",
        "lag_law.py",
        "lag_fit.py",
        "coherence_score.py",
        "dependence.py",
        "innovations.py",
        "dependence_fit.json",
        "likelihood_fit.json",
        "development_replay.json",
    )
    return {name: digest(HERE / name) for name in names}


def panels(partial=False):
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    ref = np.load(DATA / "train.npy", mmap_mode="r")[..., 0]
    ts = np.asarray(cfg["origins"])
    pos = ts - int(np.load(DATA / "hours.npy")[0])
    scale = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    q, _, _, layouts = examples()
    for key, (g, mask, members) in layouts.items():
        ids = cfg["split"]["layouts"][key]
        use = ref[:, ids]
        np.testing.assert_array_equal(np.isfinite(use[pos]), mask)
        u, _ = direction(g, pos, use)
        _, S = laws(g, q, mask)
        order = [
            r["seed"]
            for r in read(HERE / "development_replay.json")
            if r["layout"] == key
        ]
        assert tuple(order) == SEEDS
        xi = np.stack(members, axis=-1)
        jac = []
        features = []
        for seed in SEEDS:
            with np.load(STORE / "development" / f"{seed}_{key}.npz") as f:
                L = np.linalg.cholesky(
                    trajectory(f["f"].astype(float), f["r"].astype(float))
                )
                jac.append(np.log(scale * f["s"] * np.diagonal(L, axis1=-2, axis2=-1)))
            with np.load(prior.packet(seed, key)) as f:
                np.testing.assert_array_equal(ts, f["ts"])
                np.testing.assert_array_equal(q, f["q"])
                features.append(np.stack([f["C"], f["D"]], axis=-2))
        v = np.stack(features, axis=-1)
        volume = np.stack(jac, axis=-1)
        for i in [0, 1, 91, 179] if partial else range(len(ts)):
            keep = np.isfinite(xi[i, :, -1, 0])
            np.testing.assert_array_equal(keep, np.isfinite(xi[i, :, -1, 1]))
            z = xi[i, keep].transpose(1, 0, 2)
            assert (
                z.shape == (7, keep.sum(), 2)
                and keep.sum() >= 8
                and np.isfinite(z).all()
            )
            yield (
                q[keep],
                S(i)[:, keep][:, :, keep],
                z,
                volume[i, keep].mean(0),
                u[i],
                v[i, keep],
            )
        if partial:
            break


def normal_equations(stream):
    W = weights()
    H = np.zeros((21, 2, 2))
    right = np.zeros((21, 2))
    count = 0
    tic = monotonic()
    for q, S, z, jac, u, v in stream:
        g = loc.components(q, W)
        for i in range(2):
            components = loc.local_blocks(S, g, u, loc.feature(v[:, 0, :, i]))
            a, b = loc.moments(components, z[..., i])
            H += a
            right += b
            count += 1
        if count % 180 == 0:
            print("whitened moments", count, round(monotonic() - tic, 1), flush=True)
    return H / count, right / count, count


def coefficients(H, b):
    x, opt = spec.solve(H, b, "state")
    state = old.parameters()["state"]

    def loss(d):
        return float(
            np.einsum("ki,kij,kj", d, H, d)
            - 2 * np.sum(d * b)
            + spec.RIDGE * np.sum(d * d)
        )

    opt["transfer_objective"] = loss(state)
    np.testing.assert_allclose(loss(x), opt["objective"], atol=1e-10)
    assert opt["objective"] <= min(opt["transfer_objective"], 0.0) + opt["gap"] + 1e-8
    return x, opt


def fit():
    from local_direction_scores import development

    prior.verify()
    H, b, n = normal_equations(panels())
    assert n == 1080
    x, opt = coefficients(H, b)
    print(opt, flush=True)
    frame = development(x, panels())
    param = pd.DataFrame(
        dict(first=spec.LEFT, second=spec.RIGHT, radial=x[:, 0], odd=x[:, 1])
    )
    table(PARAMETERS, param)
    table(DEV, frame)
    dump(
        FIT,
        dict(
            inputs=first_inputs(),
            params=digest(PARAMETERS),
            development=digest(DEV),
            models=loc.MODELS,
            simultaneous=loc.FAMILY,
            speed=loc.SPEED,
            coefficients=x.tolist(),
            diagnostics=opt,
            panels=n // 2,
            members=n,
            calibration="2019",
        ),
    )
    np.testing.assert_array_equal(parameters(), x)


def parameters():
    doc = read(FIT)
    assert doc["inputs"] == first_inputs() and doc["params"] == digest(PARAMETERS)
    assert doc["development"] == digest(DEV)
    assert (
        tuple(doc["models"]) == loc.MODELS and tuple(doc["simultaneous"]) == loc.FAMILY
    )
    assert doc["diagnostics"]["gap"] < 5e-7 and doc["speed"] == loc.SPEED
    p = np.array(doc["coefficients"])
    assert p.shape == (21, 2)
    assert (
        np.linalg.eigvalsh(spec.certificate(spec.lift(p, "state"))).min()
        >= spec.EPS - 1e-9
    )
    return p


def forecasts():
    import velocity_age as age

    info = dict(spectral=old.evidence(), velocity=age.evidence(), fit=digest(FIT))
    d = inputs()
    record = dict(names=d["names"], ts=d["ts"], coefficients=parameters())
    with np.load(old.EXT) as f:
        np.testing.assert_array_equal(d["ts"], f["ts"])
        record["u"] = f["u"]
    vel = []
    for seed in SEEDS:
        with np.load(age.path("spatial", seed)) as f:
            np.testing.assert_array_equal(d["ts"], f["ts"])
            np.testing.assert_array_equal(d["names"], f["names"])
            # The last pass at the query, shape (issue, query, version, xy).
            vel.append(np.stack([f["C"][:, :, 1], f["D"][:, :, 1]], axis=2))
    record["v"] = np.stack(vel, axis=-1)
    assert record["v"].shape == (2676, 150, 2, 2, 2)
    return record, info


def evidence(inventory=False):
    if inventory and not ISSUE.is_file():
        return dict(
            pending=[k.name for k in (prior.REPLAY, FIT, ISSUE) if not k.is_file()]
        )
    record, info = forecasts()
    assert read(ISSUE) == dict(info, delivery=digest(DEST))
    with np.load(DEST) as f:
        assert set(record) == set(f.files)
        for key, v in record.items():
            np.testing.assert_array_equal(f[key], v)
    return dict(issued=digest(ISSUE), fit=digest(FIT), delivery=digest(DEST))


def issue():
    record, info = forecasts()
    buf = io.BytesIO()
    np.savez(buf, **record)
    immutable(DEST, buf.getvalue())
    dump(ISSUE, dict(info, delivery=digest(DEST)))
    print(evidence(), flush=True)


def check():
    from local_direction_scores import development

    H, b, n = normal_equations(panels(True))
    assert n == 8
    x, opt = coefficients(H, b)
    print(opt, flush=True)
    frame = development(x, panels(True), partial=True)
    print(frame[["name", "nll", "factor0"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "fit", "issue"])
    assert (
        __debug__
        and not (HERE / "evaluation_seal.json").exists()
        and not (STORE / "verification").exists()
    )
    stage = parser.parse_args().stage
    {"check": check, "fit": fit, "issue": issue}[stage]()
