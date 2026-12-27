"""Verify aggregate arithmetic and masks on synthetic observations. No cache access."""

import csv
from collections import defaultdict
from itertools import product

import numpy as np

from alignment import (
    CELLS,
    DIRECTIONS,
    FIELDS,
    HERE,
    LEADS,
    PUBLIC,
    SEEDS,
    SOURCE,
    TERMS,
    decompose,
    digest,
    draws,
    complete_mask,
    paired_products,
    read,
    require,
)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=0)


def synthetic():
    # Different numbers of valid receivers at two issues. Vary both seeds independently.
    valid = np.array([[True, True, False], [True, True, True]])
    rng = np.random.default_rng(2512)
    errors = rng.normal(size=(4, 2, 2, 2, 3, 1))
    errors[..., 0, 2, 0] = np.nan
    for centre in (False, True):
        same, gap = decompose(errors, valid, centre)
        other = paired_products(errors, valid, centre)
        close(gap, 0)
        scores = draws(
            same[..., 0, :].mean((0, 1)), other[..., 0, :].mean((0, 1)), np.array([[0.5, 0.5]])
        )[0]
        computed = []
        for i, h, seed in product(range(2), repeat=3):
            e = errors[:, h, :, i, :, 0][:, :, valid[i]]
            if centre:
                e = e - e.mean(-1, keepdims=True)
            a, b, c, f = e[:, seed]
            g, q = b - a, c - a
            q2 = e[2, 1 - seed] - e[0, 1 - seed]
            net = f @ f - b @ b - c @ c + a @ a
            add = b + c - a
            computed.append(
                np.array([net, 2 * (g @ q), f @ f - add @ add, g @ g, q @ q, g @ q2]) / len(a)
            )
        ref = np.mean(computed, axis=0)
        close(scores[[0, 1, 2, 3, 4, -2]], ref)
        close(
            scores[[-3, -1]],
            [ref[1] / (2 * np.sqrt(ref[3] * ref[4])), ref[5] / np.sqrt(ref[3] * ref[4])],
        )
    # A missing interior lead disqualifies that receiver for both endpoints.
    y = np.zeros((121, 3, 7))
    y[0, 0, 3] = np.nan
    y[:2, 2, 5] = np.nan
    _, valid = complete_mask(y)
    np.testing.assert_array_equal(valid.sum(0), [120, 121, 0])


def arithmetic(d):
    close(d["interaction"], d["e11_2"] - d["e10_2"] - d["e01_2"] + d["e00_2"])
    close(d["joint_minus_additive"], d["e11_2"] - d["additive_2"])
    close(d["joint_minus_additive"], d["d2"] + d["twice_additive_d"])
    close(d["interaction"], d["twice_gq"] + d["joint_minus_additive"])
    scale = np.sqrt(d["g2"] * d["q2"])
    close(d["cosine"], d["twice_gq"] / (2 * scale))
    if "cross_gq" in d:
        close(d["cross_cosine"], d["cross_gq"] / scale)


def aggregates():
    checks = read(HERE / "checks.json")
    for name, key in checks["source_sha256"].items():
        p = HERE.parent / name
        require(p.resolve().is_relative_to(HERE.parent), "Unexpected input path")
        require(digest(p) == key, "Use exact LF source bytes for " + name)
    seal = read(SOURCE / "evaluation_seal.json")
    source = {
        f"{r['entry']['model']}_{r['entry']['seed']}": r["entry"]["data"]
        for r in seal["content"]["entries"]
        if r["training"].get("arm") in {c + str(h) for c in CELLS for h in range(2)}
    }
    require(len(source) == 16 and source == checks["prediction_sha256"], "Frozen fits differ")
    meta = read(PUBLIC / "projection_checks.json")
    require(all(meta[k] == v for k, v in checks["counts"].items()), "Coverage changed")
    require(
        all(meta["resampling"][k] == checks[k] for k in ("days", "draws", "seed")),
        "Blocks changed",
    )
    effects = {
        (r["direction"], r["lead"]): r
        for r in rows(PUBLIC / "projection_effects.csv")
        if r["name"] == "GQ"
    }
    members = {
        (r["direction"], r["lead"], r["model"], r["seed"]): float(r["loss"])
        for r in rows(PUBLIC / "projection_members.csv")
        if r["layout"] == "new"
    }
    summary = defaultdict(dict)
    for r in rows(HERE / "summary.csv"):
        key = tuple(r[k] for k in ("direction", "lead", "H", "seed"))
        term = r["term"]
        require(term not in summary[key], "Duplicate term")
        v = [float(r[k]) for k in ("estimate", "lo", "hi")]
        require(np.isfinite(v).all() and v[1] <= v[2], "Invalid interval")
        summary[key][term] = v[0]
        if key[2:] == ("both", "both") and term == "interaction":
            close(v, [float(effects[key[:2]][k]) for k in ("estimate", "lo", "hi")])
    require(len(summary) == 36, "Incomplete groups")
    for (direction, lead, h, s), d in summary.items():
        require(set(d) == set(FIELDS if s == "both" else (*TERMS, "cosine")), "Wrong terms")
        arithmetic(d)
        if h != "both" and s != "both":
            for c in CELLS:
                close(d["e" + c + "_2"], members[direction, lead, c + h, s])
        else:
            parts = (
                [summary[direction, lead, h, str(k)] for k in SEEDS]
                if s == "both"
                else [summary[direction, lead, str(k), s] for k in range(2)]
            )
            for name in TERMS:
                close(d[name], np.mean([x[name] for x in parts]))
    years = rows(HERE / "years.csv")
    require(len(years) == 8, "Missing year strata")
    for direction, lead in product(DIRECTIONS, LEADS):
        panel = [r for r in years if r["direction"] == direction and int(r["lead"]) == lead]
        require([int(r["year"]) for r in panel] == [2025, 2026], "Issue years differ")
        n = [int(r["issues"]) for r in panel]
        close(n, [1460, 1216])
        close(sum(int(r["site_issues"]) for r in panel), meta["site_issues"])
        for row in panel:
            arithmetic({k: float(row[k]) for k in FIELDS})
        full = summary[direction, str(lead), "both", "both"]
        for field in (*TERMS, "cross_gq"):
            close(full[field], np.average([float(r[field]) for r in panel], weights=n))
        close(
            full["cross_gq"],
            np.mean([summary[direction, str(lead), h, "both"]["cross_gq"] for h in ("0", "1")]),
        )


if __name__ == "__main__":
    synthetic()
    aggregates()
    print(
        "Verified synthetic calculations, 16 frozen digests, 64 member MSEs, "
        "4 published interaction intervals, 36 groups and 8 year strata."
    )
