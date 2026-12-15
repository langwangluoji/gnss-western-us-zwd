"""Paired uncertainty over nonoverlapping blocks of ten consecutive origins."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
from score import rows, root, macro
import numpy as np
import csv, json, hashlib
from pathlib import Path

here = Path(__file__).parent
draw = np.random.default_rng(17042).multinomial(18, [1 / 18] * 18, 1000)
weights = np.vstack([np.ones(18), draw])


def bootstrap(a):
    # 3 layouts by 180 origins by 223 stations by 8 metrics
    a = np.concatenate([a, a[..., 6:] - a[..., :1]], -1).astype("f8")

    def pool(x):
        return x.reshape(3, 18, 10, 223, 8).sum(2).transpose(1, 0, 2, 3).reshape(18, -1)

    n = pool(np.isfinite(a))
    sq = pool(np.nan_to_num(a) ** 2)
    result = []
    for w in np.array_split(weights, 10):
        count = w @ n
        val = np.sqrt((w @ sq) / np.where(count, count, np.nan)).reshape(
            len(w), 3, 223, 8
        )
        m = np.nanmean(val, axis=2).mean(1)
        result.append(np.stack([m[:, 0], m[:, 1:7].mean(1), m[:, 6], m[:, 7]], 1))
    return np.concatenate(result)


def save(name, fields, records):
    with (here / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(records)


def main():
    results = {}
    strata = []
    geo = np.load(root / "data_v1/geometry.npz")["dev"]
    for seed in (17, 42):
        for model, e in rows(seed):
            a = e[1::3]
            results.setdefault(model, []).append(bootstrap(a))
            for k, label in [
                (0, "west_east"),
                (1, "south_north"),
                (2, "elevation"),
                (7, "coast_feature"),
            ]:
                for side, sel in enumerate(
                    [
                        geo[:, k] <= np.median(geo[:, k]),
                        geo[:, k] > np.median(geo[:, k]),
                    ]
                ):
                    if not sel.any():
                        continue
                    r = macro(a[:, :, sel])
                    strata.append([model, seed, label, side, r[0], r[1:].mean(), r[6]])
    save("strata.csv", "model seed split above_median h0 mean1_6 h6", strata)
    avg = {k: np.mean(v, 0) for k, v in results.items() if len(v) == 2}
    contrasts = []
    pairs = [
        ("p6_lstm", "p6_late"),
        ("p6_flow", "p6_lstm"),
        ("p6_physical", "p6_flow"),
        ("p6_physical", "p6_smooth"),
        ("p7_adaptive", "p7_fixed"),
        ("p7_drift", "p7_adaptive"),
        ("p7_balance", "p7_drift"),
        ("p7_balance", "p7_damp"),
        ("p7_adaptive", "p7_scheduled"),
    ]
    for k in avg:
        if k == "joint":
            continue
        parent = k.rsplit("_", 1)[0]
        pairs.append(
            (
                k,
                (
                    parent
                    if parent in avg
                    and k.split("_")[-1]
                    in ("still", "rotate", "flip", "shuffle", "static", "nolag")
                    else "joint"
                ),
            )
        )
    for a, b in pairs:
        if a not in avg or b not in avg:
            continue
        diff = avg[a] - avg[b]
        for metric, x in zip(["h0", "mean1_6", "h6", "delta6"], diff.T):
            contrasts.append(
                [
                    a,
                    b,
                    metric,
                    *np.round([x[0], *np.quantile(x[1:], [0.025, 0.975])], 6),
                ]
            )
    save("paired20.csv", "model reference metric difference lower upper", contrasts)
    evidence = []
    for folder in (root / "p6_dynamics", root / "p7_routing"):
        for f in sorted(folder.glob("*/done")):
            log = [
                json.loads(line)
                for line in (f.parent / "log.jsonl").read_text().splitlines()
            ]
            evidence.append(
                [
                    folder.name,
                    f.parent.name,
                    log[-1]["step"],
                    next(r["step"] for r in log if r["best"] == log[-1]["best"]),
                    f.read_text(),
                    hashlib.sha256((f.parent / "best.pt").read_bytes()).hexdigest(),
                    hashlib.sha256((f.parent / "errors.npz").read_bytes()).hexdigest(),
                ]
            )
    save(
        "runs.csv",
        "batch model steps selected_step code_sha256 best_sha256 errors_sha256",
        evidence,
    )


if __name__ == "__main__":
    main()
