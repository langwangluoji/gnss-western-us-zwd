"""Post hoc decomposition on the already released western hourly panel only."""

# ruff: noqa: E402
# Configure numerical threads and the 2019 source directory before importing array code.

import argparse
import csv
import hashlib
import json
import os
import sys
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261225_field_learning"
PUBLIC = SOURCE / "evidence"
FORMULAS = HERE.parent / "20261227_message_overlap"
sys.path.insert(0, str(FORMULAS))
# Pure array functions only. The earlier development data loader is never called.
from overlap import DIRECTIONS, LEADS, SEEDS, TERMS, decompose, issue_weights
from cross_seed import paired_products

DEFAULT = HERE.parents[2] / "artifacts/ground_field_v2/field_learning/external"
CELLS = ("00", "10", "01", "11")
FIELDS = (*TERMS, "cosine", "cross_gq", "cross_cosine")
SHAPE = (2676, 150, 7)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def released(cache):
    receipt = read(PUBLIC / "release.json")
    seal = SOURCE / "evaluation_seal.json"
    require(
        receipt["published"] == "85d3253d7ea590874bc16bb170a2443b51938d37"
        and digest(seal) == receipt["seal"],
        "Expected the original western seal",
    )
    folder = cache / "verification"
    marker = read(folder / "opened.json")
    require(
        marker["commit"] == receipt["published"]
        and marker["seal"] == receipt["seal"]
        and marker["checked"] == receipt["opened"],
        "Wrong release marker",
    )
    target = folder / "hourly_pairs.npz"
    require(digest(target) == receipt["data"], "Wrong verification archive")
    with np.load(target, allow_pickle=False) as p:
        times, y = p["ts"], p["y"].astype(float)
    day = np.arange(np.datetime64("2025-01-01"), np.datetime64("2026-11-01"))
    expected = day.astype("datetime64[h]").astype(int) + np.arange(len(day)) % 6
    np.testing.assert_array_equal(times, (expected[:, None] + np.arange(0, 24, 6)).ravel())
    require(y.shape == SHAPE == tuple(receipt["shape"]), "Unexpected release shape")
    np.testing.assert_array_equal(np.isfinite(y).sum((0, 1)), receipt["valid_by_lead"])
    return times, y, read(seal)["content"]["entries"]


def complete_mask(y):
    live = np.isfinite(y)
    eligible = live.sum(0) >= 120
    return eligible, eligible.all(-1) & live.all(-1)


def fixed_mask(y, checks):
    eligible, valid = complete_mask(y)
    np.testing.assert_array_equal(eligible.sum(0), np.full(7, 148))
    n = valid.sum(1)
    counts = dict(
        eligible_stations=int(eligible.all(-1).sum()),
        input_issues=len(y),
        retained=int((n >= 12).sum()),
        site_issues=int(n.sum()),
        minimum_n=int(n.min()),
        maximum_n=int(n.max()),
    )
    require(
        list(counts.values()) == [148, 2676, 2676, 261880, 59, 120]
        and all(checks[k] == v for k, v in counts.items()),
        "Changed spatial support",
    )
    return valid, counts


def load_errors(cache, entries, target):
    # Group by GQ, then H, seed, issue, receiver and lead.
    errors = np.empty((4, 2, 2, *SHAPE[:2], len(LEADS)), dtype=float)
    hashes = {}
    for i, h, j in product(range(4), range(2), range(2)):
        cell, seed = CELLS[i] + str(h), SEEDS[j]
        (bundle,) = [
            r for r in entries if r["entry"]["model"] == cell and r["entry"]["seed"] == seed
        ]
        entry, train = bundle["entry"], bundle["training"]
        require(
            train["arm"] == cell
            and train["steps"] == 26000
            and train["weights"] == entry["weights"]
            and train["seed"] == seed,
            "Expected original 26k fit",
        )
        name = f"{cell}_{seed}"
        path = cache / "predicted" / (name + ".npz")
        hashes[name] = digest(path)
        require(hashes[name] == entry["data"], "Prediction mismatch " + name)
        with np.load(path, allow_pickle=False) as p:
            pred = p["p"]
            require(pred.shape == SHAPE and np.isfinite(pred).all(), "Incomplete " + name)
            errors[i, h, j] = pred[..., list(LEADS)] - target[..., list(LEADS)]
    return errors, hashes


def draws(terms, cross, weights):
    """Same-seed and crossed products share each energy after averaging both seeds."""
    np.testing.assert_allclose(terms[:, 3:5], cross[:, 1:3], rtol=1e-12, atol=1e-12)
    # Use the same issue multiplicities for every member and quantity.
    raw = weights @ np.column_stack((terms, cross[:, 0]))
    length = np.sqrt(raw[:, 3] * raw[:, 4])
    scores = np.column_stack(
        (raw[:, :-1], raw[:, 1] / (2 * length), raw[:, -1], raw[:, -1] / length)
    )
    require(
        np.isfinite(scores).all() and abs(scores[:, [-3, -1]]).max() <= 1 + 1e-12,
        "Invalid cosine",
    )
    return scores


def check_members(values, direction):
    with (PUBLIC / "projection_members.csv").open() as f:
        expected = {
            (r["model"], int(r["seed"]), int(r["lead"])): float(r["loss"])
            for r in csv.DictReader(f)
            if r["direction"] == direction and r["layout"] == "new"
        }
    gaps = []
    for h, s, k in product(range(2), repeat=3):
        ref = [expected[cell + str(h), SEEDS[s], LEADS[k]] for cell in CELLS]
        gaps.extend(abs(values[h, s, :, k, 7:11].mean(0) - ref))
    require(max(gaps) < 1e-8, "Member MSE mismatch")
    return float(max(gaps))


def summarize(times, valid, errors, checks, report):
    with (PUBLIC / "projection_effects.csv").open() as f:
        expected = {
            (r["direction"], int(r["lead"])): [float(r[k]) for k in ("estimate", "lo", "hi")]
            for r in csv.DictReader(f)
            if r["name"] == "GQ"
        }
    info = checks["resampling"]
    require(
        [info[k] for k in ("draws", "seed", "days", "time_blocks")] == [4096, 25122026, 14, 48],
        "Changed resampling",
    )
    weights = issue_weights(times, info)
    # The 2026 subset ends in October. Do not re-apply eligibility by year.
    years = times.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    rows, annual = [], []
    for direction in DIRECTIONS:
        centre = direction == "contrast"
        terms, closure = decompose(errors, valid, centre)
        cross = paired_products(errors, valid, centre)
        report[direction] = {
            "max_identity_error": closure,
            "max_member_error": check_members(terms, direction),
        }
        for k, lead in enumerate(LEADS):
            for h, seed in product(("both", 0, 1), ("both", *SEEDS)):
                ih = slice(None) if h == "both" else slice(h, h + 1)
                i = None if seed == "both" else SEEDS.index(seed)
                ix = slice(None) if i is None else slice(i, i + 1)
                block = terms[ih, ix, :, k, :].mean((0, 1))
                if seed == "both":
                    other = cross[ih, :, :, k, :].mean((0, 1))
                    scores = draws(block, other, weights)
                    fields = FIELDS
                else:
                    raw = weights @ block
                    scores = np.column_stack(
                        (raw, raw[:, 1] / (2 * np.sqrt(raw[:, 3] * raw[:, 4])))
                    )
                    fields = (*TERMS, "cosine")
                stats = np.vstack((scores[0], np.quantile(scores[1:], [0.025, 0.975], axis=0)))
                if h == seed == "both":
                    np.testing.assert_allclose(
                        stats[:, 0], expected[direction, lead], atol=1e-8, rtol=0
                    )
                    print(
                        direction,
                        lead,
                        "interaction, twice_gq, joint_minus_additive, cosine, crossed",
                    )
                    print(stats[:, [0, 1, 2, -3, -1]])
                    for year in (2025, 2026):
                        ix = years == year
                        values = draws(block, other, ix[None] / ix.sum())[0]
                        annual.append(
                            [
                                year,
                                direction,
                                lead,
                                int(ix.sum()),
                                int(valid[ix].sum()),
                                *(f"{x:.12g}" for x in values),
                            ]
                        )
                for name, col in zip(fields, stats.T, strict=True):
                    rows.append([direction, lead, h, seed, name, *(f"{v:.12g}" for v in col)])
    return rows, annual


def write_table(filename, header, rows):
    with (HERE / filename).open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)


def main(cache, write):
    times, y, entries = released(cache)
    checks = read(PUBLIC / "projection_checks.json")
    valid, counts = fixed_mask(y, checks)
    errors, hashes = load_errors(cache, entries, y)
    report = dict(
        counts=counts,
        prediction_sha256=hashes,
        draws=4096,
        days=14,
        seed=25122026,
        source_sha256={
            p.relative_to(HERE.parent).as_posix(): digest(p)
            for p in (
                HERE / "plan.json",
                HERE / "alignment.py",
                FORMULAS / "overlap.py",
                FORMULAS / "cross_seed.py",
                PUBLIC / "release.json",
                SOURCE / "evaluation_seal.json",
                PUBLIC / "projection_checks.json",
                PUBLIC / "projection_members.csv",
                PUBLIC / "projection_effects.csv",
            )
        },
    )
    rows, annual = summarize(times, valid, errors, checks, report)
    if write:
        write_table(
            "summary.csv",
            ["direction", "lead", "H", "seed", "term", "estimate", "lo", "hi"],
            rows,
        )
        write_table(
            "years.csv", ["year", "direction", "lead", "issues", "site_issues", *FIELDS], annual
        )
        (HERE / "checks.json").write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=os.getenv("ZWD_FIELD_CACHE", DEFAULT))
    parser.add_argument(
        "--write", action="store_true", help="Write only local aggregate tables"
    )
    args = parser.parse_args()
    main(args.cache, args.write)
