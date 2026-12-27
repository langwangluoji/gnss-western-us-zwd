"""Paired 2019 field-error decomposition. Python 3.11+ and NumPy.

Run python -B overlap.py --write from this directory with the local error cache.
Run python -B test_overlap.py for synthetic and public aggregate checks.
"""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261225_field_learning"
FIT = HERE.parents[2] / "artifacts/ground_field_v2/field_learning/fit"
SEEDS = (17, 42)
LEADS = (0, 6)
DIRECTIONS = ("all", "contrast")
TERMS = ("interaction", "twice_gq", "joint_minus_additive", "g2", "q2",
         "d2", "twice_additive_d", "e00_2", "e10_2", "e01_2", "e11_2", "additive_2")


def panel(checks, layouts):
    """The published input hashes fix both member identities and finite masks."""
    cells = {}
    times = valid = None
    for gq, h, seed in product(("00", "10", "01", "11"), (0, 1), SEEDS):
        name = f"{gq}{h}_{seed}"
        path = FIT / name / "errors.npz"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checks["input_hashes"][name]:
                raise ValueError(f"Changed archive {name}")
        with np.load(path, allow_pickle=False) as bundle:
            indices = [bundle["layouts"].tolist().index(label) for label in layouts]
            e = bundle["errors"][indices]
            if times is None:
                times, valid = bundle["origins"], np.isfinite(e[0])
                if times.min() < 429528 or times.max() + 6 >= 438288:
                    raise ValueError("Expected 2019 origins only")
            np.testing.assert_array_equal(bundle["origins"], times)
            np.testing.assert_array_equal(np.isfinite(e), np.broadcast_to(valid, e.shape))
            cells[gq, h, seed] = e[..., list(LEADS)].astype(float)
    eligible = (valid.sum(axis=0) >= checks["minimum"]).all(axis=-1)
    complete = valid.all(axis=-1) & eligible
    size = complete.sum(axis=1)
    np.testing.assert_array_equal(
        [len(times), eligible.sum(), (size >= 12).sum(), size.sum(), size.min(), size.max()],
        [checks[k] for k in ("input_issues", "eligible_stations", "retained",
                             "site_issues", "minimum_n", "maximum_n")])
    if size.min() < 12:
        raise ValueError("Original panel retained every issue")
    # Each cell has axes H, seed, layout, issue, site, lead.
    errors = [np.stack([[cells[k, h, s] for s in SEEDS] for h in (0, 1)])
              for k in ("00", "10", "01", "11")]
    return times, complete, errors


def project(errors, valid, centre):
    """Invalid receivers never enter a product or mean."""
    mask = valid[..., None]
    n = mask.sum(axis=-2)

    def transform(e):
        v = np.where(mask, e, 0.0)
        if centre:
            v = np.where(mask, v - (v.sum(axis=-2) / n)[..., None, :], 0.0)
        return v

    return tuple(map(transform, errors)), n


def decompose(errors, valid, centre):
    """Per issue and member."""
    (a, b, c, f), n = project(errors, valid, centre)

    def inner(a, b):
        return np.sum(a * b, axis=-2) / n
    g, q = b - a, c - a
    additive = a + g + q
    d = f - additive
    aa, bb, cc, ff, ss = (inner(x, x) for x in (a, b, c, f, additive))
    result = np.stack([ff - bb - cc + aa, 2 * inner(g, q), ff - ss,
                       inner(g, g), inner(q, q), inner(d, d), 2 * inner(additive, d),
                       aa, bb, cc, ff, ss], axis=-1)
    closure = np.stack([result[..., 0] - result[..., 1] - result[..., 2],
                        result[..., 2] - result[..., 5] - result[..., 6]])
    np.testing.assert_allclose(closure, 0, atol=1e-9, rtol=0)
    return result, float(np.max(np.abs(closure)))


def issue_weights(times, info):
    block = (times // 24 - times.min() // 24) // info["days"]
    groups, labels, counts = np.unique(block, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(counts, info["issues_per_time_block"])
    n = len(groups)
    rng = np.random.default_rng(info["seed"])
    draws = rng.multinomial(n, np.full(n, 1 / n), size=info["draws"])
    weights = np.vstack((np.ones(n), draws))[:, labels.ravel()]
    return weights / weights.sum(axis=1, keepdims=True)


def pooled(weights, values):
    """Pool inner products before taking the cosine in each paired draw."""
    scores = weights @ values
    cos = scores[:, 1] / (2 * np.sqrt(scores[:, 3] * scores[:, 4]))
    if not np.isfinite(cos).all() or np.max(np.abs(cos)) > 1 + 1e-12:
        raise ValueError("Invalid pooled cosine")
    return np.column_stack((scores, cos))


def check_members(terms, layouts, direction):
    """Check all H, seed and layout assignments before averaging any cells."""
    with (SOURCE / "development_projection_members.csv").open() as f:
        source = {(r["model"], int(r["seed"]), r["layout"], int(r["lead"])): float(r["loss"])
                  for r in csv.DictReader(f) if r["direction"] == direction}
    averaged = terms.mean(axis=3)
    for i, j, k, l in product(range(2), range(2), range(3), range(2)):
        expected = [source[key + str(i), SEEDS[j], layouts[k], LEADS[l]]
                    for key in ("00", "10", "01", "11")]
        np.testing.assert_allclose(averaged[i, j, k, l, 7:11], expected, atol=1e-8, rtol=0)


def main(write):
    checks = json.loads((SOURCE / "development_projection_checks.json").read_bytes())
    plan = json.loads((HERE / "plan.json").read_bytes())
    times, valid, errors = panel(checks, plan["layouts"])
    weights = issue_weights(times, checks["resampling"])
    with (SOURCE / "development_projection_effects.csv").open() as f:
        published = {(int(r["lead"]), r["direction"]):
                     [float(r[k]) for k in ("estimate", "lo", "hi")]
                     for r in csv.DictReader(f) if r["name"] == "GQ"}
    rows = []
    for direction in DIRECTIONS:
        terms, closure = decompose(errors, valid, direction == "contrast")
        check_members(terms, plan["layouts"], direction)
        print(direction, "maximum identity discrepancy", closure)
        for j, lead in enumerate(LEADS):
            for h, seed in product(("both", 0, 1), ("both", *SEEDS)):
                il = [0, 1] if h == "both" else [h]
                sl = [0, 1] if seed == "both" else [SEEDS.index(seed)]
                values = terms[il][:, sl, :, :, j].mean(axis=(0, 1, 2))
                scores = pooled(weights, values)
                stats = np.vstack((scores[0], np.quantile(scores[1:], [.025, .975], axis=0)))
                if h == seed == "both":
                    np.testing.assert_allclose(stats[:, 0], published[lead, direction],
                                               atol=1e-8, rtol=0)
                    print(lead, "interaction, twice_gq, joint_minus_additive, cosine")
                    print(stats[:, [0, 1, 2, -1]])
                for term, col in zip((*TERMS, "cosine"), stats.T, strict=True):
                    rows.append([direction, lead, h, seed, term, *(f"{x:.12g}" for x in col)])
    if write:
        with (HERE / "summary.csv").open("w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["direction", "lead", "H", "seed", "term", "estimate", "lo", "hi"])
            out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="publish aggregates only")
    main(parser.parse_args().write)
