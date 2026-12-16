"""Summaries for paired probabilistic evaluation on 2019 only."""

from compare import here, root, np, macro, csv, bootstrap
from audit import weights


def save(name, columns, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)


def summarize():
    results = {}
    contrasts = {}
    for path in sorted((root / "p10_process").glob("*/done")):
        folder = path.parent
        arm, seed = folder.name.split("_")
        with (folder / "by_origin.csv").open() as src:
            raw = list(csv.DictReader(src))
        archive = np.load(folder / "errors.npz")
        keys = ["nll", "crps", "coverage90", "ellipse95_or_width", "area", "count"]
        groups = {}
        for row in raw:
            groups.setdefault(row["metric"], []).append([float(row[k]) for k in keys])
        for j, density in enumerate([10, 20, 40]):
            e = archive["errors"][j::3]
            rm = macro(e)
            for k, vs in groups.items():
                a = np.array(vs).reshape(9, 180, 6)[j::3]
                total = a.sum((0, 1))
                assert total[-1] > 0 and np.isfinite(total).all()
                results.setdefault((arm, density, k), {})[seed] = np.r_[
                    rm[0],
                    rm[1:].mean(),
                    rm[6],
                    macro(e[..., 6] - e[..., 0]),
                    np.nanmean(e[..., 6]),
                    total[:-1] / total[-1],
                ]
                if j == 1:
                    vals = weights @ a.sum(0).reshape(18, 10, 6).sum(1)
                    contrasts.setdefault((arm, k), {})[seed] = vals[:, :3] / vals[:, 5:]
    rows = []
    for key, v in results.items():
        if len(v) == 2:
            v["avg"] = np.mean(list(v.values()), 0)
        for seed, x in v.items():
            rows.append([*key, seed, *np.round(x, 6)])
    save(
        "probability.csv",
        "model percent metric seed h0 mean1_6 h6 delta6 bias6 nll crps coverage90 ellipse95_or_width area",
        rows,
    )
    rows = []
    for (arm, k), v in contrasts.items():
        if len(v) != 2 or not k.endswith("full"):
            continue
        for b, m in [
            (arm, k.replace("full", "independent")),
            ("diag", k),
            ("temporal", k),
        ]:
            ref = contrasts.get((b, m), {})
            if len(ref) != 2 or (b, m) == (arm, k):
                continue
            diff = np.mean([v[s] - ref[s] for s in v], 0)
            for name, x in zip(["nll", "crps", "coverage90"], diff.T):
                rows.append(
                    [
                        arm,
                        k,
                        b,
                        m,
                        name,
                        *np.round([x[0], *np.quantile(x[1:], [0.025, 0.975])], 6),
                    ]
                )
    save(
        "probability_pairs.csv",
        "model metric ref ref_metric score diff lower upper",
        rows,
    )


if __name__ == "__main__":
    summarize()
