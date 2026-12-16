"""Paired station-macro scores. Recompute after each completed run."""

import numpy as np
from pathlib import Path
import csv, sys

root = Path("artifacts/ground_field_v2")
out = root / "p6_dynamics"


def macro(a):
    count = np.isfinite(a).sum(1)
    sq = np.nansum(a.astype("f8") ** 2, axis=1)
    return np.nanmean(np.sqrt(sq / np.where(count, count, np.nan)), axis=1).mean(0)


def rows(seed):
    ref = np.load(
        root / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz"
    )
    e = ref["errors"]
    yield "joint", e
    p = np.load(root / f"p5_graph/errors_{seed}.npz")
    np.testing.assert_allclose(p["joint"], e, atol=0.001)
    for a in p.files:
        if a != "joint":
            yield "p5_" + a, p[a]
    for f in sorted(out.glob(f"*_{seed}/*.npz")) + sorted(
        (root / "p7_routing").glob(f"*_{seed}/*.npz")
    ):
        if f.stem == "tmp" or not (f.parent / "done").exists():
            continue
        x = np.load(f)
        for k in ["origins", "layouts"]:
            assert np.array_equal(x[k], ref[k])
        yield f.parent.parent.name[:3] + f.parent.name[:-3] + (
            "" if f.stem == "errors" else "_" + f.stem
        ), x["errors"]


def main():
    scores = {}
    for seed in (17, 42):
        for name, e in rows(seed):
            if name == "joint":
                mask = np.isfinite(e)
            assert np.array_equal(mask, np.isfinite(e))
            for i, density in enumerate([10, 20, 40]):
                a = e[i::3]
                r = macro(a)
                inc = macro(a[..., 6] - a[..., 0])
                scores.setdefault((name, density), {})[seed] = np.r_[
                    r, r[1:].mean(), inc, np.nanmean(a[..., 6])
                ]
    path = Path(__file__).parent / "scores.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "percent",
                "seed",
                *["h" + str(i) for i in range(7)],
                "mean1_6",
                "delta6_rmse",
                "bias6_pooled",
            ]
        )
        for key, values in scores.items():
            if len(values) == 2:
                values["avg"] = np.mean(list(values.values()), 0)
            for s, v in values.items():
                w.writerow([*key, s, *np.round(v, 6)])
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
