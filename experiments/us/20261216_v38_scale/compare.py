from pathlib import Path
import sys, csv

here = Path(__file__).resolve().parent
sys.path.append(str(here.parent / "20261215_v37_dynamics"))
from audit import bootstrap, root, np, macro


def main():
    summary = {}
    blocks = {}
    for seed in (17, 42):
        ref = np.load(
            root / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz"
        )
        paths = {
            "joint": ref,
            "drift": np.load(root / f"p7_routing/drift_{seed}/errors.npz"),
        }
        for f in sorted((root / "p8_scale").glob(f"*_{seed}/*.npz")):
            if f.stem == "tmp" or not (f.parent / "done").exists():
                continue
            paths[f.parent.name[:-3] + ("" if f.stem == "errors" else "_" + f.stem)] = (
                np.load(f)
            )
        for name, x in paths.items():
            for k in ("layouts", "origins"):
                assert np.array_equal(ref[k], x[k])
            e = x["errors"]
            assert np.array_equal(np.isfinite(e), np.isfinite(ref["errors"]))
            blocks.setdefault(name, []).append(bootstrap(e[1::3]))
            for j, density in enumerate((10, 20, 40)):
                a = e[j::3]
                r = macro(a)
                summary.setdefault((name, density), {})[seed] = np.r_[
                    r, r[1:].mean(), macro(a[..., 6] - a[..., 0]), np.nanmean(a[..., 6])
                ]

    def save(name, header, rows):
        path = here / name
        with path.with_suffix(".tmp").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)
        path.with_suffix(".tmp").replace(path)

    rows = []
    for k, v in summary.items():
        if len(v) == 2:
            v["avg"] = np.mean(list(v.values()), 0)
        for seed, x in v.items():
            rows.append([*k, seed, *np.round(x, 6)])
    save(
        "scores.csv",
        "model density seed h0 h1 h2 h3 h4 h5 h6 mean1_6 delta6 bias6",
        rows,
    )
    rows = []
    for k, v in blocks.items():
        if k in ("joint", "drift") or len(v) != 2:
            continue
        for b in ["joint", "drift"] + (
            ["globalmix"]
            if k == "mix" and len(blocks.get("globalmix", [])) == 2
            else []
        ):
            for label, x in zip(
                ("h0", "mean1_6", "h6", "delta6"),
                (np.mean(v, 0) - np.mean(blocks[b], 0)).T,
            ):
                rows.append(
                    [
                        k,
                        b,
                        label,
                        *np.round([x[0], *np.quantile(x[1:], [0.025, 0.975])], 6),
                    ]
                )
    save("paired20.csv", "model ref metric diff lower upper", rows)


if __name__ == "__main__":
    main()
