"""Project archived 2019 development fields onto issue-specific receiver graphs."""

# ruff: noqa: E402
import os
import sys
from pathlib import Path

for name in (
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPATIAL = HERE.parent / "spatial"
sys.path.insert(0, str(SPATIAL))

from paired import panel, get, digest, table, dump, SOURCE
from resampling import multiplicities

SCALES = (100, 50, 200)
SEEDS = (17, 42)
MODELS = ("111", "attention")
LEADS = (0, 6)
BANDS = ("constant", "low", "middle", "high", "total")
CENTERS = ("raw", "within_month")


def basis(km, scale):
    d = np.linalg.norm(km[:, None, :] - km[None, :, :], axis=-1)
    w = np.exp(-d / scale)
    np.fill_diagonal(w, 0)
    lap = np.diag(w.sum(1)) - w
    val, v = np.linalg.eigh(lap)
    np.testing.assert_allclose(val[0], 0, atol=1e-11)
    np.testing.assert_allclose(np.abs(v[:, 0].mean()), 1 / np.sqrt(len(km)), rtol=1e-8)
    splits = [np.array([0]), *np.array_split(np.arange(1, len(km)), 3)]
    cuts = [s[0] for s in splits[1:]]
    gap = min((val[k] - val[k - 1]) / val[-1] for k in cuts)
    assert gap > 1e-11, "A near degeneracy straddles two frequency groups"
    return v, splits, gap


def load_panel():
    ts, q, truth, labels, keep, valid, density = panel()
    y = truth[:, keep].astype(float)
    meta = {
        "issues": len(ts),
        "groups": len(keep),
        "records": int(valid.sum()),
        "sites_min": int(valid.sum(1).min()),
        "sites_max": int(valid.sum(1).max()),
        "layouts": [k for k, n in zip(labels, density) if n == 182],
        "residuals": {},
        "plan": digest(HERE / "plan.json"),
        "script": digest(HERE / "spectrum.py"),
        "paired": digest(SPATIAL / "paired.py"),
        "dev_statistics": digest(SOURCE / "dev_statistics.py"),
    }
    arrays = []
    for model in MODELS:
        for seed in SEEDS:
            e, h = get(model, seed, ts, labels)
            meta["residuals"][f"{model}_{seed}"] = h
            err = e[density == 182][:, :, keep, :]
            assert np.array_equal(
                np.isfinite(err).all(-1), np.broadcast_to(valid, err.shape[:-1])
            )
            arrays.append(err[..., list(LEADS)].astype(float))
    residuals = np.concatenate(arrays, axis=0)
    obs = y[None, ..., list(LEADS)]
    assert obs.shape == (1, len(ts), len(keep), len(LEADS))
    # A shared truth, twelve predictions and twelve errors, for both leads.
    raw = np.concatenate((obs, obs + residuals, residuals), axis=0)
    raw = np.where(valid[None, :, :, None], raw, 0.0)
    assert np.isfinite(raw).all()
    centered = np.zeros_like(raw)
    for j, h in enumerate(LEADS):
        when = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
        for month in np.unique(when):
            f = when == month
            mask = valid[f]
            vals = raw[..., j][:, f]
            means = vals.sum(1) / np.maximum(1, mask.sum(0))
            centered[..., j][:, f] = np.where(mask[None], vals - means[:, None], 0.0)
            np.testing.assert_allclose(centered[..., j][:, f].sum(1), 0, atol=1e-9)
    np.testing.assert_allclose(centered[1:13] - centered[:1], centered[13:], atol=1e-10)
    return ts, q[:, :2] * 1000, valid, np.stack([raw, centered]), meta


def projections(km, valid, a, meta):
    # scale, issue, center, lead, band, input vector
    out = np.empty((len(SCALES), len(valid), 2, 2, len(BANDS), 25))
    gaps = []
    sizes = []
    maximum = 0.0
    for t, ok in enumerate(valid):
        n = int(ok.sum())
        array = a[:, :, t, :, :][:, :, ok, :].transpose(2, 0, 3, 1).reshape(n, -1)
        energy = (array**2).mean(axis=0)
        for i, scale in enumerate(SCALES):
            v, bands, gap = basis(km[ok], scale)
            gaps.append(gap)
            if not i:
                sizes.append([len(b) for b in bands])
            coeff = (v.T @ array) ** 2
            pieces = np.stack([coeff[b].sum(0) / n for b in bands], -1)
            error = np.abs(pieces.sum(-1) - energy)
            maximum = max(maximum, float(error.max()))
            np.testing.assert_allclose(pieces.sum(-1), energy, atol=1e-9, rtol=1e-11)
            np.testing.assert_allclose(
                pieces[:, 0], array.mean(0) ** 2, atol=1e-7, rtol=1e-7
            )
            out[i, t] = (
                np.column_stack((pieces, energy))
                .reshape(2, 2, 25, 5)
                .transpose(0, 1, 3, 2)
            )
    meta.update(
        min_relative_eigengap=float(min(gaps)),
        max_parseval_mm2=maximum,
        min_modes=np.min(sizes, 0).tolist(),
        max_modes=np.max(sizes, 0).tolist(),
    )
    return out


def summarize(ts, values, meta):
    truth = values[..., 0]
    pred = values[..., 1:13].reshape(*truth.shape, 2, 6)
    errors = values[..., 13:].reshape(*truth.shape, 2, 6)
    savings = errors[..., 1, :] - errors[..., 0, :]
    mean = savings.mean(-1)
    t = (ts // 24 - ts.min() // 24) // 14
    _, ix = np.unique(t, return_inverse=True)
    counts = multiplicities(len(np.unique(t)), 4096, np.random.default_rng(20261227))[
        :, ix
    ]
    weights = counts / counts.sum(axis=1, keepdims=True)
    # Only uncentered observations enter the resampling family.
    draws = np.einsum("rt,sthb->rshb", weights, mean[:, :, 0])
    sd = draws[1:].std(axis=0, ddof=1)
    standardized = np.abs(draws[1:] - draws[0]) / np.maximum(sd, 1e-12)
    c = float(np.quantile(standardized.max((1, 2, 3)), 0.95))
    meta.update(blocks=len(np.unique(t)), draws=4096, critical=c, family=int(sd.size))
    overview = []
    members = []
    for i, j, h, b in np.ndindex(len(SCALES), 2, 2, len(BANDS)):
        idx = (i, slice(None), j, h, b)
        key = dict(scale_km=SCALES[i], center=CENTERS[j], lead=LEADS[h], band=BANDS[b])
        g, a = errors[idx].mean((0, 2))
        delta = a - g
        half = c * sd[i, h, b] if not j else np.nan
        if not j:
            np.testing.assert_allclose(delta, draws[0, i, h, b], atol=1e-9)
        overview.append(
            dict(
                **key,
                truth=truth[idx].mean(),
                graph=pred[idx][:, 0].mean(),
                attention=pred[idx][:, 1].mean(),
                graph_mse=g,
                attention_mse=a,
                gain=delta,
                sim_lo=delta - half,
                sim_hi=delta + half,
                positive=int((savings[idx].mean(0) > 0).sum()),
            )
        )
        for m in range(6):
            members.append(
                dict(
                    **key,
                    seed=SEEDS[m // 3],
                    layout=meta["layouts"][m % 3],
                    graph=pred[idx][:, 0, m].mean(),
                    attention=pred[idx][:, 1, m].mean(),
                    graph_mse=errors[idx][:, 0, m].mean(),
                    attention_mse=errors[idx][:, 1, m].mean(),
                    gain=savings[idx][:, m].mean(),
                )
            )
    return pd.DataFrame(overview), pd.DataFrame(members)


def main():
    ts, km, valid, data, meta = load_panel()
    values = projections(km, valid, data, meta)
    overview, members = summarize(ts, values, meta)
    table(HERE / "bands.csv", overview)
    table(HERE / "members.csv", members)
    meta["outputs"] = {
        name: digest(HERE / name) for name in ["bands.csv", "members.csv"]
    }
    dump(HERE / "checks.json", meta)
    print(overview[overview.scale_km == 100].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
