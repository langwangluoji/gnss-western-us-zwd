"""Exact space-time density and finite-network averages under the global bound."""

from time import monotonic

import numpy as np
import pandas as pd
from scipy.linalg import cholesky

from domain import HERE, read, table
from catalog import SEEDS, PRED
from lag_fit import weights, COLUMNS
from lag_law import lower_solve
from spectral_fit import EXT, evidence
from spectral import FAMILY, MODEL, FITS, basis, parameters, covariance
from coherence_score import laws
from point_analysis import eligible_mask
from innovations import trajectory
from law_intervals import crps
from resampling import Blocks, DRAWS, stats

AGG = ["se", "variance", "coverage", "width", "crps"]
METRICS = [*COLUMNS, *[f"{k}_{j}" for j in ("six", "period") for k in AGG]]
Q90 = 1.6448536269514722


def aggregate_weights(L, sd):
    """Return innovation weights, time first, for two spatial averages."""
    # Y_i = mu_i + diag(s_i) L_i xi_i.
    local = L * sd[..., None]
    e = np.stack([local[:, 6], local[:, 1:].mean(axis=1)], axis=-1)
    return e.transpose(1, 0, 2).reshape(-1, 2) / len(sd)


def observation(y, forecast):
    p, s, f, r = forecast
    L = np.linalg.cholesky(trajectory(f.astype(float), r.astype(float)))
    e = y - p
    z = np.linalg.solve(L, (e / s)[..., None])[..., 0]
    jac = np.log(s * np.diagonal(L, axis1=-2, axis2=-1))
    err = np.array([e[:, 6].mean(), e[:, 1:].mean()])
    return z.T, jac.mean(0), aggregate_weights(L, s), err


def score(C, z, jac, weights=None, error=None):
    """C may be overwritten. Return per-seed rows."""
    n, m = z.shape[1:]
    L = cholesky(C.T, lower=True, check_finite=False, overwrite_a=True)
    w = lower_solve(L, z.reshape(-1, m)).reshape(7, n, m)
    density = jac + np.log(np.diag(L)).reshape(7, n).mean(1, keepdims=True)
    quad = np.square(w).mean(1)
    cond = 0.5 * np.log(2 * np.pi) + density + 0.5 * quad
    output = np.vstack([cond.mean(0), density.mean(0), quad.mean(0), cond])
    if weights is not None:
        # weights has [7n, two summaries, seed]. Score both members separately.
        Q = L.T @ weights.reshape(len(C), -1)
        variance = np.square(Q).sum(0).reshape(2, m)
        std = np.sqrt(variance)
        cal = np.stack(
            [
                error**2,
                variance,
                abs(error) <= Q90 * std,
                2 * Q90 * std,
                crps(error, std),
            ],
            axis=1,
        )
        output = np.vstack([output, cal.reshape(10, m)])
    return output.T


def compare(
    names, S, A, z, jac, fits, ball, u, shuffled=None, weights=None, error=None
):
    items = []
    for name in names:
        x = parameters(name, fits, ball, u, shuffled)
        C = covariance(S, A, x)
        items.append(score(C, z, jac, weights, error))
    values = np.stack(items)
    np.testing.assert_allclose(
        values[:, :, 3],
        np.broadcast_to(values[:1, :, 3], values[:, :, 3].shape),
        atol=1e-11,
        rtol=1e-11,
    )
    return values


def development(fits, ball, cases):
    start = monotonic()
    values = []
    names = MODEL[:-1]
    for S, A, z, J, u in cases:
        values.append(compare(names, S, A, z, J, fits, ball, u))
        if len(values) % 45 == 0:
            print("density", len(values), round(monotonic() - start, 2), flush=True)
    assert len(values) == 540
    a = np.asarray(values).mean(axis=(0, 2))
    frame = pd.DataFrame(a, columns=COLUMNS, index=names)
    previous = pd.read_csv(HERE / "development_lag.csv").set_index("name")
    for new, old in (("ball", "full"), ("parent", "parent")):
        np.testing.assert_allclose(
            frame.loc[new], previous.loc[old], atol=1e-9, rtol=1e-10
        )
    table(HERE / "development_spectral.csv", frame.rename_axis("name").reset_index())
    print(frame.round(7).to_string())


def records(sample, y, forecasts, fits, ball, u, shuffle):
    mask = np.isfinite(sample["z"][sample["ts"] - sample["start"]])
    _, S = laws(sample["g"], sample["q"], mask)
    A = basis(sample["q"], weights())
    visible = eligible_mask(y).all(-1)[None] & np.isfinite(y).all(-1)
    keep = visible.sum(1) >= 8
    out = np.zeros((len(y), len(MODEL), len(SEEDS), len(METRICS)))
    start = monotonic()
    for i in np.flatnonzero(keep):
        ok = visible[i]
        members = [
            observation(y[i, ok].astype(float), [k[i, ok] for k in packet])
            for packet in forecasts
        ]
        z, J, w, e = [np.stack(v, axis=-1) for v in zip(*members)]
        out[i] = compare(
            MODEL,
            S(i)[:, ok][:, :, ok],
            A[:, :, ok][:, :, :, ok],
            z,
            J,
            fits,
            ball,
            u[i],
            u[shuffle[i]],
            w,
            e,
        )
        if (i + 1) % 200 == 0:
            print(
                "spectral estimates", i + 1, round(monotonic() - start, 1), flush=True
            )
    np.testing.assert_allclose(out[..., 0], out[..., 3:10].mean(-1), atol=1e-10)
    assert keep.any() and np.isfinite(out).all()
    return out, keep


def intervals(b, raw, keep):
    pooled = raw.mean(2)
    trials = b.series(pooled.reshape(len(keep), -1), keep[:, None].astype(float))
    trials = trials.reshape(len(trials), len(MODEL), len(METRICS))
    np.testing.assert_allclose(trials[0], pooled[keep].mean(0))
    rows = []
    for j, metric in enumerate(METRICS):
        bank = dict(zip(MODEL, trials[:, :, j].T))
        for pair in (
            *FAMILY,
            "full-parent",
            "state-reverse",
            "state-even",
            "even-parent",
            "state-parent",
        ):
            a, c = pair.split("-")
            bank[pair] = bank[a] - bank[c]
        rows.append(
            stats(bank, simultaneous=FAMILY if metric == "nll" else None).assign(
                metric=metric, issues=int(keep.sum())
            )
        )
    members = []
    for j, name in enumerate(MODEL):
        for k, seed in enumerate(SEEDS):
            record = raw[keep, j, k].mean(0)
            members.append(dict(name=name, seed=seed, **dict(zip(METRICS, record))))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(members)


def run(sample, y, folder, seal, draws=DRAWS):
    assert seal["fixed"]["spectral"] == evidence()
    with np.load(EXT) as d:
        np.testing.assert_array_equal(d["ts"], sample["ts"])
        params = {k: d[k] for k in FITS}
        ball, u, perm = d["ball"], d["u"], d["shuffle"]
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    panel = []
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as p:
            panel.append((p["p"].astype(float), p["s"] * cal, p["f"], p["r"]))
    raw, ok = records(sample, y, panel, params, ball, u, perm)
    df, seed = intervals(Blocks(sample["ts"], sample["q"], draws=draws), raw, ok)
    first = pd.read_csv(folder / "lag_scores.csv")
    assert first.issues.eq(ok.sum()).all()
    for key, k in (("ball", "full"), ("parent", "parent")):
        v = df[df.name == key].set_index("metric").estimate
        z = first[first.name == k].set_index("metric").estimate
        np.testing.assert_allclose(v.loc[COLUMNS], z.loc[COLUMNS], atol=1e-9, rtol=1e-9)
    parent = pd.read_csv(folder / "field.csv")
    sub = parent[(parent.model == "field_ml") & (parent.group == "network")].iloc[0]
    chk = df[df.name == "parent"].set_index("metric").estimate
    for a, c in zip(
        AGG, ("mean_se6", "mean_var6", "mean_cover6", "mean_width6", "mean_crps6")
    ):
        np.testing.assert_allclose(chk[f"{a}_six"], sub[c], atol=1e-8, rtol=1e-9)
    table(folder / "spectral_scores.csv", df)
    table(folder / "spectral_members.csv", seed)
