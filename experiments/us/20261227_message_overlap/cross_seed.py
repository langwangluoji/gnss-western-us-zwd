"""Post hoc sensitivity to a shared baseline fit. See cross_seed_plan.json."""

import argparse
import csv
import json

import numpy as np

from overlap import DIRECTIONS, HERE, LEADS, SOURCE, issue_weights, panel, project


def paired_products(errors, valid, centre):
    """Keep H fixed and reverse only the seed axis of q."""
    (a, b, c), n = project(errors[:3], valid, centre)
    g, q = b - a, (c - a)[:, ::-1]
    return np.stack([x.sum(axis=-2) / n for x in (g * q, g * g, q * q)], axis=-1)


def main(write):
    checks = json.loads((SOURCE / "development_projection_checks.json").read_bytes())
    plan = json.loads((HERE / "plan.json").read_bytes())
    times, valid, errors = panel(checks, plan["layouts"])
    weights = issue_weights(times, checks["resampling"])
    rows = []
    for direction in DIRECTIONS:
        values = paired_products(errors, valid, direction == "contrast")
        for j, lead in enumerate(LEADS):
            for h in ("both", 0, 1):
                group = values if h == "both" else values[[h]]
                products = weights @ group[:, :, :, :, j].mean(axis=(0, 1, 2))
                dot, g2, q2 = products.T
                cosine = dot / np.sqrt(g2 * q2)
                if not np.isfinite(cosine).all() or np.max(np.abs(cosine)) > 1 + 1e-12:
                    raise ValueError("Invalid cross-seed cosine")
                for name, x in zip(("gq", "g2", "q2", "cosine"), (dot, g2, q2, cosine)):
                    col = (x[0], *np.quantile(x[1:], [0.025, 0.975]))
                    rows.append([direction, lead, h, name, *(f"{v:.12g}" for v in col)])
                print(*rows[-1])
    if write:
        with (HERE / "cross_seed.csv").open("w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["direction", "lead", "H", "term", "estimate", "lo", "hi"])
            out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write cross_seed.csv only")
    main(parser.parse_args().write)
