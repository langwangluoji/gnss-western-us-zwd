"""Add a shared offset to the 2019 field law, calibrated on 2024 references."""

import numpy as np
import pandas as pd

from update_inputs import F, released, SEEDS, write
from domain import STORE, digest, inputs, read, HIST, utc
from resampling import Blocks, stats
from coherence_score import laws
from innovations import trajectory
from field_law import dense, mean_variance
from law_intervals import crps
from scipy.linalg import solve_triangular

Q90 = 1.6448536269514722
SCALE = np.asarray(read(F / "dependence_fit.json")["scale"])
MARGINS = ("original", "scale_x")
METRICS = ["nll"] + [
    f"{who}_{metric}{h}"
    for h in [0, 6]
    for who in ["network", "marginal"]
    for metric in ["coverage", "width", "crps"]
]


def fit(sample):
    """Off-diagonal raw second moment within a common masked 2024 fold."""
    path = STORE / "margin/out_of_fold.npz"
    meta = read(F / "margin_references.json")
    assert digest(path) == meta["output"]
    with np.load(path) as file:
        y = file["y"][:, :, 0].astype(float)
        s = file["s"][..., 0].astype(float) * SCALE[0]
        p = file["p"][..., 0].astype(float)
        ts = file["ts"]
    assert len(ts) == 366 and ts.min() >= utc("2024-01-01")
    assert ts.max() + 6 < utc("2025-01-01")
    folds = pd.read_csv(
        F / "regional/western_reference_folds.csv", dtype={"station": str}
    )
    np.testing.assert_array_equal(folds.station, sample["refs"])
    ref = HIST / "series/references.npz"
    assert digest(ref) == meta["series"]
    with np.load(ref) as f:
        np.testing.assert_array_equal(f["names"], sample["refs"])
        obs = f["hourly"].transpose(0, 2, 1).reshape(-1, 182)[ts - utc("2021-01-01")]
    np.testing.assert_allclose(obs[np.isfinite(y)], y[np.isfinite(y)])
    eligible = np.isfinite(y).sum(0) >= 60
    assert eligible.sum() == meta["sites"][0]
    rows = []
    for fold in range(8):
        ids = np.flatnonzero(folds.fold.to_numpy() == fold)
        mask = np.isfinite(obs)
        mask[:, ids] = False
        _, corr = laws(sample["g"], sample["g"][ids], mask)
        est = []
        for i in range(len(ts)):
            keep = eligible[ids] & np.isfinite(y[i, ids])
            pick = ids[keep]
            if len(pick) < 8:
                continue
            assert not mask[i, pick].any() and mask[i].sum() >= 24
            R = corr(i)[0][np.ix_(keep, keep)]
            a, b = np.triu_indices(len(pick), 1)
            r = y[i, pick] - p[:, i, pick]
            sigma = s[:, i, pick]
            emp = (r[:, a] * r[:, b]).mean(1)
            pred = (sigma[:, a] * sigma[:, b] * R[a, b]).mean(1)
            est.append((emp, pred))
        v = np.asarray(est)
        assert v.shape[1:] == (2, 2) and np.isfinite(v).all()
        for j, seed in enumerate(SEEDS):
            empirical, predicted = v[:, :, j].mean(0)
            rows.append(
                dict(
                    fold=fold,
                    seed=seed,
                    issues=len(v),
                    cross_moment=empirical,
                    covariance=predicted,
                    excess=empirical - predicted,
                )
            )
    dev = pd.DataFrame(rows)
    v = max(0.0, np.average(dev.excess, weights=dev.issues))
    write("offset_fit", dev.assign(variance=v))
    return v


def gaussian(y, s):
    return np.asarray(
        [np.mean(abs(y) <= Q90 * s), 2 * Q90 * np.mean(s), np.mean(crps(y, s))]
    )


def shift_members(draws, variance, rng):
    """Apply the fitted law to samples [draw, station, lead] for a single issue.

    Axis zero indexes independent joint samples from the original predictive
    law. A shared offset across the last two axes preserves every contrast
    within each sample. The deterministic predictive mean remains unchanged.
    """
    x = np.asarray(draws, dtype=float)
    if x.ndim != 3 or not np.isfinite(variance) or variance < 0.0:
        raise ValueError("Expected a draw-site-lead array and nonnegative variance")
    return x + rng.normal(0.0, np.sqrt(variance), (len(x), 1, 1))


def panel(error, sd, L, S, v, audit=False):
    """One common offset. Matrix determinant lemma and Sherman-Morrison."""
    n, h = error.shape
    # Whiten residual and offset simultaneously, first over time then space.
    rhs = np.stack((error / sd, 1 / sd), -1)
    small = np.linalg.solve(L, rhs).transpose(1, 0, 2)
    B = np.linalg.cholesky(S)
    W = np.stack(
        [
            solve_triangular(t, r, lower=True, check_finite=False)
            for t, r in zip(B, small)
        ]
    )
    x, a = W.reshape(-1, 2).T
    logdet_half = (
        np.log(sd).sum()
        + np.log(L.diagonal(axis1=-2, axis2=-1)).sum()
        + np.log(B.diagonal(axis1=-2, axis2=-1)).sum()
    )
    base = 0.5 * np.log(2 * np.pi) + (logdet_half + 0.5 * (x @ x)) / (n * h)
    correction = (
        0.5 * (np.log1p(v * (a @ a)) - v * (x @ a) ** 2 / (1 + v * (a @ a))) / (n * h)
    )
    mean_var = mean_variance(sd, L, S)
    values = []
    for extra, score in [(0.0, base), (v, base + correction)]:
        row = [score]
        for k in (0, 6):
            row.extend(gaussian(error[:, k].mean(), np.sqrt(mean_var[k] + extra)))
            row.extend(gaussian(error[:, k], np.sqrt(sd[:, k] ** 2 + extra)))
        values.append(row)
        if audit:
            cov = dense(L, S) * np.outer(sd.ravel(), sd.ravel()) + extra
            root = np.linalg.cholesky(cov)
            z = np.linalg.solve(root, error.ravel())
            direct = 0.5 * np.log(2 * np.pi) + (
                np.log(np.diag(root)).sum() + 0.5 * (z @ z)
            ) / (n * h)
            np.testing.assert_allclose(score, direct, atol=1e-10, rtol=1e-10)
            for k in (0, 6):
                np.testing.assert_allclose(
                    cov[k::h, k::h].mean(), mean_var[k] + extra, rtol=1e-10
                )
            delta = np.eye(n * h)[0] - np.eye(n * h)[-1]
            np.testing.assert_allclose(
                delta @ cov @ delta, delta @ (cov - extra) @ delta
            )
    return np.array(values)


def run():
    sample = inputs()
    v = fit(sample)
    print("Masked-reference common variance", v, flush=True)
    if v == 0:
        return
    y = released(sample)
    valid = np.isfinite(y).all(-1) & (np.isfinite(y).sum(0) >= 120).all(-1)[None]
    assert (valid.sum(1) >= 8).all()
    ok = np.isfinite(sample["z"][sample["ts"] - sample["start"]])
    _, field = laws(sample["g"], sample["q"], ok)
    raw = np.empty((2, len(y), 2, 2, len(METRICS)))
    meta = read(F / "margin_issued.json")["members"]
    for j, seed in enumerate(SEEDS):
        file = STORE / f"predicted/continued_{seed}.npz"
        assert digest(file) == meta[str(seed)]["original"]
        with np.load(file) as f:
            p = f["p"].astype(float)
            s = f["s"].astype(float) * SCALE
            features, ar = f["f"].astype(float), f["r"].astype(float)
        other = STORE / f"margin/adapted_{seed}.npz"
        assert digest(other) == meta[str(seed)]["data"]
        with np.load(other) as a:
            np.testing.assert_array_equal(a["mu_scale_x"], p)
            alt = a["sd_scale_x"]
        for i, m in enumerate(valid):
            k = np.flatnonzero(m)
            L = np.linalg.cholesky(trajectory(features[i, k], ar[i, k]))
            S = field(i)[:, k][:, :, k]
            err = y[i, k] - p[i, k]
            for margin_ix, sd in enumerate([s[i, k], alt[i, k]]):
                raw[j, i, margin_ix] = panel(err, sd, L, S, v)
                if i in (0, len(valid) - 1):
                    panel(err[:12], sd[:12], L[:12], S[:, :12, :12], v, True)
        print("offset scores", seed, flush=True)
        del p, s, features, ar, alt
    previous = pd.read_csv(F / "evidence/margin_network.csv")
    block = Blocks(sample["ts"], sample["q"])
    boot = block.series(raw.mean(0).reshape(len(y), -1), np.ones((len(y), 1))).reshape(
        -1, 2, 2, len(METRICS)
    )
    entries, family, rows = {}, [], []
    for margin_ix, label in enumerate(MARGINS):
        row = previous.query("law=='field_ml' & metric=='nll' & name==@label")
        np.testing.assert_allclose(
            boot[0, margin_ix, 0, 0], row.estimate.item(), atol=1e-9, rtol=0
        )
        for k, metric in enumerate(METRICS):
            key = label + ":" + metric
            entries[key] = boot[:, margin_ix, 1, k] - boot[:, margin_ix, 0, k]
            if metric in ("nll", "network_crps0"):
                family.append(key)
            rows.append(
                dict(
                    name=key,
                    margin=label,
                    metric=metric,
                    base=boot[0, margin_ix, 0, k],
                    adjusted=boot[0, margin_ix, 1, k],
                    seed17_delta=np.diff(raw[0, :, margin_ix, :, k]).mean(),
                    seed42_delta=np.diff(raw[1, :, margin_ix, :, k]).mean(),
                    issues=len(y),
                )
            )
    scores = pd.DataFrame(rows).merge(stats(entries, family), on="name", validate="1:1")
    write("offset_scores", scores)
    print(
        scores.loc[
            scores.sim_hi.notna(), ["name", "base", "adjusted", "sim_lo", "sim_hi"]
        ]
    )


if __name__ == "__main__":
    run()
