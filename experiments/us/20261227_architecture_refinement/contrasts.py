"""Paired spatial diagnostics for the 2019 182-reference panel, at lead zero.

Run all candidates in one call to define the simultaneous family. Use 111
alone to verify the historical panel and the two baseline score tables.
"""

# ruff: noqa: E402
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "20261227_field_mechanisms"
from scores import WORK, SEEDS, errors

sys.path.insert(0, str(OLD / "spectrum"))
from spectrum import BANDS, basis
from paired import panel
from domain import digest, dump, read, table
from resampling import Blocks, stats, time_sum

DISTANCES = ((0, 25), (25, 75), (75, 150))


def monthly(x, month, minimum):
    """Truth then fitted fields, each [issue, pair or station]. Fixed means."""
    valid = np.isfinite(x[0])
    if np.any(np.isfinite(x) != valid[None]):
        raise ValueError("Mismatched validity mask")
    raw = np.where(valid, x, 0.0)
    centered = np.zeros_like(raw)
    for m in np.unique(month):
        keep = month == m
        n = valid[keep].sum(0)
        valid[keep] &= n >= minimum
        means = raw[:, keep].sum(1) / np.maximum(n, 1)
        centered[:, keep] = raw[:, keep] - means[:, None]
    return valid, raw * valid, centered * valid


def moments(x, valid):
    """Score each member and pool squared errors before taking the final root."""

    def second(a):
        value = np.square(a).sum((1, 2)) / valid.sum()
        return np.r_[value, value.mean()]

    obs = 0.5 * second(x[:1])[0]
    mean = 0.5 * second(x[1:])
    return dict(
        obs_gamma=np.full_like(mean, obs),
        mean_gamma=mean,
        semivariance_ratio=mean / obs,
        rmse=np.sqrt(second(x[1:] - x[:1])),
    )


def paired_draws(blocks, q, i, j, valid, loss):
    """Cross time blocks with midpoint cells, reweighting already centered errors."""
    mult, index = blocks.pair_weights(q, i, j, "midpoint")

    def totals(x):
        per_time = time_sum(x, blocks.t)
        return np.einsum("dp,dp->d", blocks.B @ per_time, mult[:, index])

    count = totals(valid)
    if not (count > 0).all():
        raise ValueError("Empty midpoint bootstrap draw")
    return np.sqrt(totals(loss) / count), mult.shape[1]


def pair_scores(ts, q, fields, month):
    i, j = np.triu_indices(len(q), 1)
    distance = 1000 * np.linalg.norm(q[i, :2] - q[j, :2], axis=1)
    rows = []
    blocks = Blocks(ts, q, days=14, km=200, draws=4096)
    for lo, hi in DISTANCES:
        sel = (distance > lo) & (distance <= hi)
        a, b = i[sel], j[sel]
        ok, raw, centered = monthly(fields[..., a] - fields[..., b], month, 6)
        use = ok.any(0)
        for scale, x in (("raw", raw), ("centred", centered)):
            vals = moments(x, ok)
            rows.append(
                pd.DataFrame(vals).assign(
                    lo=lo, hi=hi, scale=scale, pairs=use.sum(), records=ok.sum()
                )
            )
        if hi == 25:
            loss = np.square(centered[1:] - centered[:1]).mean(0)
            draws, cells = paired_draws(blocks, q, a[use], b[use], ok[:, use], loss[:, use])
            np.testing.assert_allclose(draws[0], vals["rmse"][-1], atol=1e-10, rtol=0)
    return rows, draws, cells


def spectrum_scores(q, fields, month):
    """[band, member, truth/prediction/error], with equal issue weights."""
    valid, raw, centered = monthly(fields, month, 1)
    values = np.stack([raw, centered])
    vectors = np.stack(
        [
            np.broadcast_to(values[:, :1], values[:, 1:].shape),
            values[:, 1:],
            values[:, 1:] - values[:, :1],
        ],
        axis=2,
    )
    out = np.zeros((len(BANDS), *vectors.shape[:3]))
    for t, ok in enumerate(valid):
        v, bands, _ = basis(q[ok, :2] * 1000, 100)
        z = vectors[..., t, :][..., ok].reshape(-1, ok.sum()).T
        power = np.square(v.T @ z)
        parts = [power[k].sum(0) / len(v) for k in bands]
        total = np.square(z).mean(0)
        np.testing.assert_allclose(sum(parts), total, atol=1e-9, rtol=1e-11)
        out += np.stack([*parts, total]).reshape(out.shape)
    return dict(zip(("raw", "within_month"), (out / len(valid)).transpose(1, 0, 2, 3)))


def intervals(draws):
    delta = {k + "-111": v - draws["111"] for k, v in draws.items() if k != "111"}
    frame = stats(delta, simultaneous=list(delta))
    frame["change_pct"] = 100 * frame.estimate / draws["111"][0]
    return frame


def differences(rows, keys, metric):
    """Retain cells, add per-seed scores, then compare on identical cells."""
    frame = pd.concat(rows, ignore_index=True)
    if metric == "rmse":
        members = frame.loc[frame.seed != 0].copy()
        members["mse"] = members.rmse**2
        per_seed = members.groupby(["model", "seed", *keys], as_index=False).mean(numeric_only=True)
        per_seed["rmse"] = np.sqrt(per_seed.pop("mse"))
        frame = pd.concat([frame, per_seed.assign(layout="pooled")], ignore_index=True)
    on = [*keys, "seed", "layout"]
    base = frame.loc[frame.model == "111", on + [metric]].rename(columns={metric: "base"})
    result = frame.merge(base, on=on, how="left", validate="many_to_one")
    result["delta"] = result[metric] - result.base
    return result


def verify_history(pairs, spectra):
    old = pd.read_csv(OLD / "spatial/increments.csv")
    old = old.query("h == 0 and height == 'all'")
    old = old[pd.MultiIndex.from_frame(old[["lo", "hi"]]).isin(DISTANCES)]
    keys = ["lo", "hi", "scale"]
    cols = ["pairs", "records", "obs_gamma", "mean_gamma", "semivariance_ratio", "rmse"]
    new = pairs.query("model == '111' and seed == 0")
    np.testing.assert_allclose(
        new.set_index(keys)[cols].sort_index(), old.set_index(keys)[cols].sort_index(), rtol=1e-9
    )
    old = pd.read_csv(OLD / "spectrum/bands.csv").query("scale_km == 100 and lead == 0")
    keys = ["center", "band"]
    new = spectra.query("model == '111' and seed == 0")
    np.testing.assert_allclose(
        new.set_index(keys)[["truth", "prediction", "mse"]].sort_index(),
        old.set_index(keys)[["truth", "graph", "graph_mse"]].sort_index(),
        rtol=1e-9,
    )


def run(tags, out):
    if not (out.resolve().is_relative_to(WORK.resolve()) or out.resolve().is_relative_to(HERE)):
        raise ValueError("Choose a new study output directory")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", tag) for tag in tags):
        raise ValueError("Expected model names")
    ts, q, truth, labels, keep, valid, density = panel()
    stamp = hashlib.sha256(
        b"".join(np.ascontiguousarray(a).tobytes() for a in (ts, q, keep, valid, truth))
    ).hexdigest()
    if stamp != read(OLD / "spatial/inputs.json")["panel"]:
        raise ValueError("Historical physical group panel changed")
    month = ts.astype("datetime64[h]").astype("datetime64[M]")
    obs = np.where(valid, truth[:, keep, 0], np.nan).astype(float)
    members = [(s, k) for s in SEEDS for k, n in zip(labels, density) if n == 182]
    seeds, layouts = zip(*members, (0, "pooled"))
    pairs, spectra, draws, hashes = [], [], {}, {}
    for tag in dict.fromkeys(["111", *tags]):
        values = []
        for seed in SEEDS:
            e, hashes[f"{tag}_{seed}"] = errors(tag, seed, ts, labels, np.isfinite(truth))
            values.extend(e[density == 182][:, :, keep, 0])
        fields = np.concatenate([obs[None], obs + np.stack(values)])
        rows, draws[tag], cells = pair_scores(ts, q, fields, month)
        for row in rows:
            pairs.append(row.assign(model=tag, seed=seeds, layout=layouts))
        for center, scores in spectrum_scores(q, fields, month).items():
            for band, v in zip(BANDS, scores):
                pts = np.vstack([v, v.mean(0)])
                spectra.append(
                    pd.DataFrame(pts, columns=["truth", "prediction", "mse"]).assign(
                        model=tag, seed=seeds, layout=layouts, center=center, band=band
                    )
                )
    pairs = differences(pairs, ["lo", "hi", "scale"], "rmse")
    spectra = differences(spectra, ["center", "band"], "mse")
    verify_history(pairs, spectra)
    print(pairs.query("seed == 0 and hi == 25").to_string(index=False))
    if len(draws) > 1:
        ci = intervals(draws)
        print(ci.to_string(index=False))
        table(out / "contrast_intervals.csv", ci)
    table(out / "contrast_pairs.csv", pairs)
    table(out / "contrast_spectrum.csv", spectra)
    dump(
        out / "contrast_checks.json",
        dict(
            historical_replay=True,
            panel=stamp,
            inputs=hashes,
            code=digest(Path(__file__)),
            readers=digest(HERE / "scores.py"),
            stations=len(q),
            issues=len(ts),
            trajectories=int(valid.sum()),
            lead=0,
            references=182,
            family=list(draws)[1:],
            contrast="candidate minus 111, within-month (0,25] km RMSE mm",
            pooling="seed=0 pools squared losses over seeds and layouts before square root",
            month="Fixed pair-month means on >=6 common dates. Spectrum uses site-month means.",
            bootstrap=dict(
                draws=4096,
                days=14,
                km=200,
                midpoint_cells=cells,
                time_seed=25122026,
                midpoint_seed=25122028,
                simultaneous="max abs t",
            ),
            spectrum="Equal issues. Combinatorial Laplacian exp(-distance/100 km), energy in mm2.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.tags, args.out)
