"""Issue paired directions and products without consulting any observed query."""

import argparse
import io
from time import monotonic

import numpy as np
from domain import HERE, STORE, digest, dump, read, immutable, inputs
from catalog import PRED, SEEDS
from assess_law import permutation
from lag_fit import weights
from orientation import pairs
from coherence_score import laws
from innovations import trajectory
import local_direction_fit as model
import local_direction as loc
import spectral_fit as earlier
import lead_order as lead


def source():
    paths = [
        lead.PLAN,
        HERE / "lead_order.py",
        HERE / "lead_order_issue.py",
        HERE / "lead_order_scores.py",
        HERE / "orientation.py",
        HERE / "assess_law.py",
        STORE / "references.npz",
        model.ISSUE,
        HERE / "dependence_fit.json",
    ]
    for name in ("continued", "motion_zero", "motion_flip"):
        for seed in SEEDS:
            p = PRED / f"{name}_{seed}.npz"
            assert digest(p) == read(p.with_suffix(".json"))["data"]
            paths.append(p)
    return {p.name: digest(p) for p in paths}


def member(sample, v, u, shuffle, par, state, seed, limit=None):
    """v includes both C and D, but only C is used in the covariance."""
    full_ts, q = sample["ts"], sample["q"]
    ts = full_ts[:limit]
    assert v.shape == (len(full_ts), len(q), 2, 2)
    assert u.shape == (len(full_ts), 2)
    i, j, d, r = pairs(q)
    axis = lead.directions(i, j, d, v, u, shuffle)[:limit]
    assert axis.shape == (len(ts), len(i), len(lead.AXES))
    assert np.max(np.abs(axis)) <= 1.0000001 and np.isfinite(axis).all()
    if limit is None:
        np.testing.assert_array_equal(axis[:, :, 0][shuffle], axis[:, :, 2])
    mask = np.isfinite(sample["z"][ts - int(sample["start"])])
    _, S = laws(sample["g"], q, mask)
    geo = lead.PairMix(loc.components(q, weights()), i, j)
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    with np.load(PRED / f"continued_{seed}.npz") as f:
        mu = f["p"][:limit].astype(float)
        sd = f["s"][:limit] * cal
        R = trajectory(f["f"][:limit].astype(float), f["r"][:limit].astype(float))
        L = np.linalg.cholesky(R) * sd[..., None]
    D, _ = lead.determinant(mu, i, j)
    pred = np.empty((*D.shape, len(lead.PREDICTIONS)))
    pred[..., 0] = D
    for col, name in enumerate(("motion_zero", "motion_flip"), start=1):
        with np.load(PRED / f"{name}_{seed}.npz") as f:
            pred[..., col] = lead.determinant(f["p"][:limit], i, j)[0]
    tic = monotonic()
    for t in range(len(ts)):
        delta = geo.apply(L[t], S(t), u[t], v[t, :, 0], state, par)
        pred[t, ..., 3:] = D[t, ..., None] + delta
        if (t + 1) % 500 == 0:
            print("pair changes", seed, t + 1, round(monotonic() - tic, 2), flush=True)
    assert np.isfinite(pred).all()
    expected = {name: pred[..., k] for k, name in enumerate(lead.PREDICTIONS)}
    np.testing.assert_allclose(
        2 * expected["neutral"], expected["local"] + expected["opposite"], atol=1.0e-11
    )
    return dict(
        ts=ts, names=sample["names"], i=i, j=j, distance=r, axis=axis, pred=pred
    )


def evidence(inventory=False):
    if inventory and not lead.INDEX.is_file():
        return dict(pending=lead.INDEX.name)
    a = read(lead.INDEX)
    assert a["inputs"] == source()
    assert a["issued"] == {str(s): digest(lead.path(s)) for s in SEEDS}
    assert tuple(a["axes"]) == lead.AXES and tuple(a["windows"]) == lead.WINDOWS
    assert (
        tuple(a["predictions"]) == lead.PREDICTIONS
        and tuple(a["family"]) == lead.FAMILY
    )
    assert a["shape"] == [2676, 625, 2, 8]
    return dict(index=digest(lead.INDEX), issued=a["issued"])


def issue():
    model.evidence()
    sample = inputs()
    with np.load(model.DEST) as f, np.load(earlier.EXT) as g:
        np.testing.assert_array_equal(sample["ts"], f["ts"])
        np.testing.assert_array_equal(sample["names"], f["names"])
        np.testing.assert_array_equal(g["shuffle"], permutation(f["ts"]))
        np.testing.assert_array_equal(g["u"], f["u"])
        for n, seed in enumerate(SEEDS):
            rec = member(
                sample,
                f["v"][..., n],
                f["u"],
                g["shuffle"],
                f["coefficients"],
                g["state"],
                seed,
            )
            buf = io.BytesIO()
            np.savez(buf, **rec)
            p = lead.path(seed)
            immutable(p, buf.getvalue())
            with np.load(p) as z:
                for k in rec:
                    np.testing.assert_array_equal(z[k], rec[k])
            print(seed, rec["pred"].shape, digest(p), flush=True)
            del buf, rec
    dump(
        lead.INDEX,
        dict(
            inputs=source(),
            axes=lead.AXES,
            predictions=lead.PREDICTIONS,
            family=lead.FAMILY,
            windows=lead.WINDOWS,
            shape=[
                len(sample["ts"]),
                len(pairs(sample["q"])[0]),
                2,
                len(lead.PREDICTIONS),
            ],
            issued={str(s): digest(lead.path(s)) for s in SEEDS},
        ),
    )
    print(evidence(), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    assert __debug__ and not (HERE / "evaluation_seal.json").exists()
    assert not (STORE / "verification").exists()
    issue()
