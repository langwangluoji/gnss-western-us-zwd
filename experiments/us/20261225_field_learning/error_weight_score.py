"""Orthogonal decomposition of point and weighted error in the held panel."""

from functools import lru_cache

import numpy as np
import pandas as pd

from catalog import SEEDS
from domain import HERE, ROOT, read, digest, dump, table
from error_weight import BANDS, weights, bins
from point_analysis import eligible_mask
from projection_scores import trajectory
from resampling import Blocks, DRAWS, stats

MODELS = ("111", "no_increment", "no_composite", "no_both")
TERMS = ("point", "added", "combined")
LEADS = ("0", "6", "average")
BINS = (*BANDS, "all")


def basis(w, hours=7):
    """Each copy of L has the same stations. Floor W after summing over hours."""
    n = len(w)
    degree = w.sum(1)
    scale = 0.5 * n * hours / max(1.0, hours * degree.sum())
    K = np.eye(n) + scale * (np.diag(degree) - w)
    r, v = np.linalg.eigh(K)
    return r, v.T.copy()


def decompose(error, w, r, left):
    """Error is [site, model, member, lead], jointly valid."""
    n = len(w)
    if error.shape[0] != n or error.shape[-1] != 7:
        raise ValueError("Expected complete seven-lead fields")
    raw = error.reshape(n, -1)
    transform = left @ raw
    energy = transform**2 / n
    use = np.eye(len(BANDS))[bins(r)]
    groups = np.column_stack([use, np.ones(n)])
    point = energy.T @ groups
    added = energy.T @ ((r - 1.0)[:, None] * groups)
    actual = np.stack([point, added, point + added], axis=-2)
    # Independent computation from the original scalar sums.
    p = (raw**2).mean(0)
    v = w.sum(1)
    d = 7 * 0.5 * ((raw**2).T @ v - (raw * (w @ raw)).sum(0)) / max(1.0, 7 * v.sum())
    gap = float(
        max(np.max(np.abs(actual[:, 0, -1] - p)), np.max(np.abs(actual[:, 1, -1] - d)))
    )
    if gap > 1e-8 or np.any(added < -1e-8):
        raise ValueError("Spectral identity failed")
    shaped = actual.reshape(*error.shape[1:], len(TERMS), len(BINS))
    stored = np.stack(
        [shaped[..., 0, :, :], shaped[..., 6, :, :], shaped.mean(-3)], axis=-3
    )
    support = np.stack([groups.mean(0), r @ groups / n])
    return stored, support, gap


def measure(q, y, forecasts, minimum=120):
    valid = (np.isfinite(y) & eligible_mask(y, minimum)[None]).all(2)
    ix = np.flatnonzero(valid.sum(1) >= 8)
    if not len(ix):
        raise ValueError("No complete fields")
    assert forecasts.shape == (len(MODELS), len(SEEDS), *y.shape)
    assert np.isfinite(forecasts).all()
    w = weights(q)

    @lru_cache(maxsize=100)
    def matrix(ix):
        block = w[np.ix_(ix, ix)]
        return block, *basis(block)

    values = []
    totals = []
    gap = 0.0
    for t in ix:
        keep = valid[t]
        e = (
            forecasts[:, :, t][:, :, keep, :].transpose(2, 0, 1, 3).astype(float)
            - y[t, keep, None, None, :]
        )
        parts, share, delta = decompose(e, *matrix(tuple(np.flatnonzero(keep))))
        gap = max(gap, delta)
        totals.append(share)
        values.append(parts)
    counts = valid.sum(1)
    report = dict(
        n=len(ix),
        total=int(counts[ix].sum()),
        minimum=int(counts[ix].min()),
        projection_n=int((counts >= 12).sum()),
        max_difference=gap,
    )
    return ix, np.stack(values), np.mean(totals, axis=0), report


def pull(tableau):
    a, b, c, d = tableau
    return {
        **dict(zip(MODELS, tableau)),
        "remove_with_composite": b - a,
        "remove_without_composite": d - c,
        "difference": (b - a) - (d - c),
    }


def compact(ts, q, bundle, draws=DRAWS):
    ix, values, totals, report = bundle
    blocks = Blocks(ts[ix], q, draws=draws, anchor=ts.min())
    keys = trajectory(blocks, values.mean(2)).swapaxes(0, 1)
    pred = pull(keys)
    rows = []
    members = []
    mean = values.mean(axis=0)
    for lead, name in enumerate(LEADS):
        for m, term in enumerate(TERMS):
            for i, band in enumerate(BINS):
                item = dict(lead=name, term=term, mode=band)
                raw = {k: v[:, lead, m, i] for k, v in pred.items()}
                rows.append(stats(raw).assign(**item))
                for h, seed in enumerate(SEEDS):
                    members.append(
                        dict(**item, seed=seed, **pull(mean[:, h, lead, m, i]))
                    )
    for v in pred.values():
        np.testing.assert_allclose(v[..., 0, :] + v[..., 1, :], v[..., 2, :], atol=1e-8)
        np.testing.assert_allclose(v[..., :-1].sum(-1), v[..., -1], atol=1e-8)
    report = dict(
        report,
        mean_frequency=dict(zip(BINS, totals[0].tolist())),
        mean_curvature=dict(zip(BINS, totals[1].tolist())),
        draws=draws,
        input_issues=len(ts),
        blocks=len(blocks.time),
    )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(members), report


def compare(scores, frame):
    estimates = frame[(frame.name == "111") & (frame.direction == "all")].set_index(
        "lead"
    )
    v = scores[
        (scores["mode"] == "all") & (scores.term == "point") & (scores.name == "111")
    ]
    errors = []
    for k in (0, 6):
        columns = ["estimate", "se", "lo", "hi"]
        a = estimates.loc[k, columns].to_numpy(float)
        b = v.loc[v.lead == str(k), columns].to_numpy(float).ravel()
        np.testing.assert_allclose(a, b, atol=3e-8, rtol=3e-9)
        errors.append(float(np.max(np.abs(a - b))))
    return max(errors)


def run(sample, y, folder, seal):
    from replicate_scores import prediction, evidence

    assert seal["fixed"]["replication"] == evidence()
    check = read(HERE / "error_weight_design.json")
    assert check["inputs"][
        (HERE / "error_weight.py").relative_to(ROOT).as_posix()
    ] == digest(HERE / "error_weight.py")
    bank = np.stack(
        [np.stack([prediction(tag, s, s) for s in SEEDS]) for tag in MODELS]
    )
    ts, q = sample["ts"], sample["q"]
    scores, members, info = compact(ts, q, measure(q, y, bank))
    if info["n"] == info["projection_n"]:
        frame = pd.read_csv(folder / "projection_loss.csv", dtype={"name": str})
        info["projection_check"] = compare(scores, frame)
    table(folder / "error_weight_effects.csv", scores)
    table(folder / "error_weight_members.csv", members)
    dump(folder / "error_weight_checks.json", info)
    print("Weighted errors verified", info, flush=True)
