"""Reproduce the released western increment analysis. CPU only, frozen inputs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261225_field_learning"
FITS = (("111", 17), ("111", 42), ("attention", 17), ("attention", 42), ("kriging", 0))
MODELS = {"111": [0, 1], "attention": [2, 3], "kriging": [4]}
PANELS = ("raw", "matched_raw", "pair_month", "common_leads")
METRICS = ("observed_gamma", "predicted_gamma", "semivariance_ratio", "amplitude",
           "rho", "rmse_mm", "normalized_mse", "one_minus_rho2", "amplitude_term")
DRAWS, SEED = 4096, 25122026


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected file hash for {path.name}")
    return path


def load_inputs():
    store = Path(os.environ["ZWD_FIELD_CACHE"])
    published = read(SOURCE / "evidence/release.json")
    seal = read(checked(SOURCE / "evaluation_seal.json", published["seal"]))["content"]
    assert read(store / "verification/receipt.json") == published
    with np.load(checked(store / "references.npz", seal["reference"])) as geo:
        xy = geo["q"][:, :2].astype(float)
        ts, names = geo["ts"], geo["names"]
    with np.load(checked(store / "verification/hourly_pairs.npz", published["data"])) as data:
        np.testing.assert_array_equal(ts, data["ts"])
        np.testing.assert_array_equal(names, data["names"])
        observed = data["y"].astype(float)
    assert list(observed.shape) == seal["shape"] == published["shape"] == [2676, 150, 7]
    assert np.all(np.diff(ts) > 0)
    valid = np.isfinite(observed)
    eligible = valid.sum(0) >= 120
    np.testing.assert_array_equal(valid.sum((0, 1)), published["valid_by_lead"])
    np.testing.assert_array_equal(eligible.sum(0), [148] * 7)
    target = np.where(eligible[None], observed, np.nan)
    forecasts = [target[..., [0, 6]]]
    for model, seed in FITS:
        if seed:
            meta, = (a["entry"] for a in seal["entries"]
                     if a["entry"]["model"] == model and a["entry"]["seed"] == seed)
            path = store / "predicted" / f"{model}_{seed}.npz"
        else:
            meta = seal["fixed"]["geostatistics"]
            path = store / "predicted/geostatistics.npz"
        assert meta["packed"] == seal["reference"]
        with np.load(checked(path, meta["data"])) as pred:
            x = pred["p"][..., [0, 6]] if seed else np.repeat(pred["kriging"][..., None], 2, axis=2)
            assert x.shape == forecasts[0].shape and np.isfinite(x).all()
            forecasts.append(x)
    return ts, xy, np.stack(forecasts, axis=-1)


def blocks(ts):
    # Exact temporal component of the original resampling.Blocks.
    groups = (ts // 24 - ts[0] // 24) // 14
    labels, block = np.unique(groups, return_inverse=True)
    n = len(labels)
    weights = np.ones((DRAWS + 1, n))
    weights[1:] = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    return block.ravel(), weights


def add_moments(out, block, diff):
    """Columns contain observed and five predicted increments in mm."""
    if not len(block):
        return
    # Keep the error sum of squares independent of the dot-product identity.
    starts = np.r_[0, np.flatnonzero(np.diff(block)) + 1]
    for k, first, last in zip(block[starts], starts, np.r_[starts[1:], len(block)]):
        x = diff[first:last]
        y, p = x[:, 0], x[:, 1:]
        e = p - y[:, None]
        out[k, 0] += len(x)
        out[k, 1] += np.einsum("i,i->", y, y)
        out[k, 2:7] += np.einsum("ij,ij->j", p, p)
        out[k, 7:12] += np.einsum("ij,i->j", p, y)
        out[k, 12:17] += np.einsum("ij,ij->j", e, e)


def accumulate(ts, values, u, v, block, h):
    data = values[:, :, h // 6, :]
    common = np.isfinite(values[:, :, :, 0]).all(2)
    months = (ts + h).astype("datetime64[h]").astype("datetime64[M]")
    totals = {key: np.zeros((int(block.max()) + 1, 17)) for key in PANELS}
    groups = {key: np.zeros(len(u), int) for key in PANELS}
    for month in np.unique(months):
        times = np.flatnonzero(months == month)
        good = np.isfinite(data[times, :, 0])
        row, pair = np.nonzero(good[:, u] & good[:, v])
        t = times[row]
        x = data[t, u[pair]] - data[t, v[pair]]
        counts = np.bincount(pair, minlength=len(u))
        groups["raw"] += counts > 0
        add_moments(totals["raw"], block[t], x)
        shared = common[t, u[pair]] & common[t, v[pair]]
        groups["common_leads"] += np.bincount(pair[shared], minlength=len(u)) > 0
        add_moments(totals["common_leads"], block[t[shared]], x[shared])
        keep = counts[pair] >= 6
        for key in ("matched_raw", "pair_month"):
            groups[key] += counts >= 6
        x, t, pair = x[keep], t[keep], pair[keep]
        add_moments(totals["matched_raw"], block[t], x)
        for col in x.T:
            sums = np.bincount(pair, weights=col, minlength=len(u))
            col -= sums[pair] / counts[pair]
        add_moments(totals["pair_month"], block[t], x)
    support = {}
    for key, g in groups.items():
        active = g > 0
        support[key] = dict(records=int(totals[key][:, 0].sum()), pairs=int(active.sum()),
                            sites=np.unique(np.r_[u[active], v[active]]).size,
                            pair_months=int(g.sum()))
    assert support["matched_raw"] == support["pair_month"]
    return support, totals


def metrics(total):
    n, yy, pp, yp, ee = (total[:, a:b] for a, b in [(0,1),(1,2),(2,7),(7,12),(12,17)])
    assert (n > 0).all() and (pp > 0).all() and (yy > 0).all()
    rho = yp / np.sqrt(yy * pp)
    amplitude = np.sqrt(pp / yy)
    tracking = 1 - rho**2
    amplitude_term = (amplitude - rho)**2
    np.testing.assert_allclose(ee/yy, tracking + amplitude_term, rtol=0, atol=2e-12)
    return np.stack([np.broadcast_to(yy/(2*n), pp.shape), pp/(2*n), pp/yy,
                     amplitude, rho, np.sqrt(ee/n), ee/yy, tracking, amplitude_term], axis=-1)


def intervals(rows, key, comparison, values):
    lo, hi = np.percentile(values[1:], [2.5, 97.5], axis=0)
    for metric, est, lower, upper in zip(METRICS, values[0], lo, hi):
        rows.append(dict(**key, comparison=comparison, metric=metric,
                         estimate=est, lo=lower, hi=upper))


def published_agreement(scores):
    prior = pd.read_csv(SOURCE / "evidence/increments.csv")
    for row in scores:
        if row["panel"] != "raw":
            continue
        mask = ((prior.model == row["model"]) & (prior.h == row["lead"]) &
                (prior.center == "raw") & (prior.design == "space") & (prior.band == row["band"]))
        old, = prior[mask].to_dict("records")
        for k, name in [("observed_gamma","observed_gamma"), ("predicted_gamma","point_gamma"),
                        ("semivariance_ratio","semivariance_ratio"), ("rho","cosine"),
                        ("rmse_mm","increment_rmse"), ("pairs","pairs"), ("records","records")]:
            np.testing.assert_allclose(row[k], old[name], rtol=1e-10, atol=1e-10)


def run():
    if not __debug__:
        raise RuntimeError("Run without -O so checks remain active")
    ts, xy, values = load_inputs()
    block, weights = blocks(ts)
    a, b = np.triu_indices(len(xy), 1)
    distances = pdist(xy) * 1000
    edges = read(HERE / "plan.json")["edges_km"]
    assert distances.min() > 0 and distances.max() <= edges[-1]
    scores, fits, results = [], [], []
    for lo, hi in zip(edges, edges[1:]):
        keep = (distances > lo) & (distances <= hi)
        band = f"km{lo}_{hi}"
        stats = {}
        for lead in (0, 6):
            support, totals = accumulate(ts, values, a[keep], b[keep], block, lead)
            for panel in PANELS:
                per_fit = metrics(weights @ totals[panel])
                key = dict(band=band, panel=panel, lead=lead)
                for (model, seed), row in zip(FITS, per_fit[0]):
                    fits.append(dict(**key, model=model, seed=seed, **support[panel],
                                     **dict(zip(METRICS, row))))
                for model, selected in MODELS.items():
                    vals = per_fit[:, selected, :].mean(1)
                    stats[lead, panel, model] = vals
                    scores.append(dict(**key, model=model, **support[panel],
                                       **dict(zip(METRICS, vals[0]))))
                    intervals(results, key, model, vals)
                    if model != "111":
                        intervals(results, key, "111-" + model, stats[lead,panel,"111"] - vals)
        for panel in PANELS:
            for model in MODELS:
                key = dict(band=band, panel=panel, lead="6-0")
                intervals(results, key, model, stats[6,panel,model] - stats[0,panel,model])
        print(band, "complete", flush=True)
    published_agreement(scores)
    for name, rows in [("scores", scores), ("fits", fits), ("intervals", results)]:
        pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False,
                                 float_format="%.13g", lineterminator="\n")
    print("All raw bins matched the original aggregate. Blocks:", weights.shape[1])


if __name__ == "__main__":
    run()
