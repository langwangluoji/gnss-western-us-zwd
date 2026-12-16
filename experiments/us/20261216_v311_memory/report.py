"""Summaries for paired probabilistic evaluation on 2019 only."""

from pathlib import Path
import sys, json, hashlib

here = Path(__file__).resolve().parent
sys.path.append(str(here.parent / "20261216_v39_history"))
from compare import root, np, macro, csv, bootstrap
from audit import weights


def save(name, columns, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns.split())
        w.writerows(rows)


def folders():
    return sorted((root / "p11_transport").glob("*/done")) + sorted(
        (root / "p12_memory").glob("*/done")
    )


def refs(arm):
    return {
        "static": ["base"],
        "forward": ["static", "reverse", "base"],
        "reverse": ["static"],
        "cnn": ["base"],
        "cnnflow": ["cnn", "forward"],
        "f168": ["base", "cnn"],
        "global": ["f336"],
        "adaptive": ["f168", "f336", "f24", "global"],
        "lag": ["adaptive", "base"],
        "flowlag": ["lag", "adaptive", "base"],
        "f336": ["f168"],
        "f24": ["f168"],
        "dual168": ["f168", "base"],
        "dualauto": [
            "dual168",
            "adaptive",
            "base",
            "dual24",
            "dual72",
            "dual336",
            "dualshared",
        ],
        "dual24": ["dual168", "base"],
        "dual72": ["dual168", "base"],
        "dual336": ["dual168", "base"],
        "dualshared": ["dual168", "base"],
    }.get(arm, [])


def points():
    runs = []
    blocks = {
        "P10": {
            str(s): bootstrap(
                np.load(root / f"p10_process/joint_{s}/errors.npz")["errors"][1::3]
            )
            for s in (17, 42)
        }
    }
    for marker in folders():
        p = marker.parent
        arm, seed = p.name.split("_")
        a = [json.loads(v) for v in (p / "log.jsonl").read_text().splitlines()]
        assert a[-1]["step"] == 40000 or a[-1]["wait"] == 4
        assert [v["step"] for v in a] == list(range(1000, a[-1]["step"] + 1, 1000))
        runs.append(
            [
                arm,
                seed,
                a[-1]["step"],
                next(v["step"] for v in a if v["best"] == a[-1]["best"]),
                marker.read_text(),
                *[
                    hashlib.sha256((p / f).read_bytes()).hexdigest()
                    for f in ("best.pt", "errors.npz")
                ],
            ]
        )
        x = np.load(p / "errors.npz")
        ref = np.load(root / f"p10_process/joint_{seed}/errors.npz")
        for k in ["layouts", "origins"]:
            assert np.array_equal(x[k], ref[k])
        assert np.array_equal(np.isfinite(x["errors"]), np.isfinite(ref["errors"]))
        blocks.setdefault(arm, {})[seed] = bootstrap(x["errors"][1::3])
    save(
        "runs.csv", "arm seed steps selected code_sha256 best_sha256 error_sha256", runs
    )
    rows = []
    for arm, v in blocks.items():
        for b in refs(arm) + (["P10"] if arm != "P10" else []):
            if len(v) != 2 or len(blocks.get(b, {})) != 2:
                continue
            diff = np.mean([x - blocks[b][s] for s, x in v.items()], 0)
            for name, x in zip(["h0", "mean1_6", "h6", "delta6"], diff.T):
                rows.append(
                    [
                        arm,
                        b,
                        name,
                        *np.round([x[0], *np.quantile(x[1:], [0.025, 0.975])], 6),
                    ]
                )
    save("points.csv", "model ref score diff lower upper", rows)


def summarize():
    results = {}
    contrasts = {}
    for path in folders():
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
            *[(b, k) for b in refs(arm)],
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
    points()
