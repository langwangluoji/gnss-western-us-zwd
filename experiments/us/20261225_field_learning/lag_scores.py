"""Time-block uncertainty for adjacent innovation dependence at fixed sites."""

from time import monotonic

import numpy as np
import pandas as pd
from domain import HERE, read, table
from catalog import SEEDS, PRED
from lag_fit import weights, coefficients, evidence, COLUMNS, DELIVERY
from lag_law import MODELS, FAMILY, scores, lag_basis
from point_analysis import eligible_mask
from coherence_score import laws
from innovations import trajectory
from resampling import Blocks, stats, DRAWS


def innovations(y, prediction, sigma, f, r):
    L = np.linalg.cholesky(trajectory(f.astype(float), r.astype(float)))
    z = np.linalg.solve(L, ((y - prediction) / sigma)[..., None])[..., 0]
    volume = np.log(sigma * np.diagonal(L, axis1=-2, axis2=-1))
    return z, volume


def records(sample, y, params, directions, forecasts):
    mask = np.isfinite(sample["z"][sample["ts"] - sample["start"]])
    _, S = laws(sample["g"], sample["q"], mask)
    A = lag_basis(sample["q"], weights())
    observed = np.isfinite(y).all(-1) & eligible_mask(y).all(-1)[None]
    start = monotonic()
    good = observed.sum(1) >= 8
    a = np.zeros((len(y), len(MODELS), len(SEEDS), len(COLUMNS)))
    for i in np.flatnonzero(good):
        ok = observed[i]
        z, volume = [], []
        for packet in forecasts:
            xi, J = innovations(y[i, ok].astype(float), *(v[i, ok] for v in packet))
            z.append(xi.T)
            volume.append(J.mean(0))
        a[i] = scores(
            S(i)[:, ok][:, :, ok],
            A[:, :, ok][:, :, :, ok],
            np.stack(z, -1),
            np.stack(volume, -1),
            directions[i],
            params,
        )
        if (i + 1) % 500 == 0:
            print("lag", i + 1, round(monotonic() - start, 1), flush=True)
    assert good.any() and np.isfinite(a).all()
    np.testing.assert_allclose(a[..., 0], a[..., 3:].mean(-1), atol=1e-11)
    np.testing.assert_allclose(
        a[..., 3], np.broadcast_to(a[:, 0:1, :, 3], a[..., 3].shape), atol=1e-11
    )
    return a, good


def intervals(blocks, raw, good):
    pooled = raw.mean(2)
    draws = blocks.series(pooled.reshape(len(good), -1), good[:, None].astype(float))
    view = draws.reshape(len(draws), len(MODELS), len(COLUMNS))
    np.testing.assert_allclose(view[0], pooled[good].mean(0))
    results = []
    for col, label in enumerate(COLUMNS):
        bank = dict(zip(MODELS, view[:, :, col].T))
        for pair in (
            *FAMILY,
            "odd-parent",
            "state-reverse",
            "state-parent",
            "full-odd",
        ):
            a, b = pair.split("-")
            bank[pair] = bank[a] - bank[b]
        results.append(
            stats(bank, simultaneous=FAMILY if label == "nll" else None).assign(
                metric=label, issues=int(good.sum())
            )
        )
    rows = []
    for k, seed in enumerate(SEEDS):
        for m, name in enumerate(MODELS):
            v = raw[good, m, k].mean(0)
            rows.append(dict(seed=seed, name=name, **dict(zip(COLUMNS, v))))
    return pd.concat(results, ignore_index=True), pd.DataFrame(rows)


def run(sample, y, folder, seal, draws=DRAWS):
    assert seal["fixed"]["lag"] == evidence()
    with np.load(DELIVERY) as p:
        np.testing.assert_array_equal(sample["ts"], p["ts"])
        u = p["u"]
    cal = np.asarray(read(HERE / "dependence_fit.json")["scale"])
    panel = []
    for seed in SEEDS:
        with np.load(PRED / f"continued_{seed}.npz") as p:
            panel.append((p["p"].astype(float), p["s"] * cal, p["f"], p["r"]))
    # Convert factors to double one issue at a time to limit peak memory.
    raw, good = records(sample, y, coefficients(), u, panel)
    samples, members = intervals(
        Blocks(sample["ts"], sample["q"], draws=draws), raw, good
    )
    parent = pd.read_csv(folder / "field.csv")
    truth = parent[(parent.model == "field_ml") & (parent.group == "network")].iloc[0]
    assert good.sum() == truth.issues_per_fit
    check = samples[samples.name == "parent"].set_index("metric").estimate
    for metric in ("nll", "log_scale", "quadratic"):
        np.testing.assert_allclose(check[metric], truth[metric], atol=1e-8, rtol=0)
    table(folder / "lag_scores.csv", samples)
    table(folder / "lag_members.csv", members)
