"""Compare paired five-density station macro errors on 2019 development data."""

import sys, json, hashlib
from pathlib import Path
import pandas as pd, numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261216_v40_evolution"))
from report import root, macro, bootstrap

out = root / "v45_temporal"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rank():
    arms = json.loads((out / "complete.json").read_text())
    base = pd.read_csv(here.parent / "20261216_v40_evolution/runs.csv")
    summary = []
    blocks = {}
    manifest = []
    bylayout = []
    ref = np.load(root / "v40_evolution/robustphysics_17/errors.npz")
    assert ref["origins"].min() >= 429528 and ref["origins"].max() + 6 < 438288
    for a in ["baseline", *arms]:
        for s in (17, 42):
            old = a == "baseline"
            folder = (
                root / f"v40_evolution/robustphysics_{s}" if old else out / f"{a}_{s}"
            )
            dense = (
                root / f"v44_density/original_robustphysics_{s}"
                if old
                else folder / "dense"
            )
            r = base[(base.arm == "robustphysics") & (base.seed == s)].iloc[0]
            assert (folder / "done").read_text() == r.code_sha256
            assert [
                json.loads(line)["step"]
                for line in (folder / "log.jsonl").read_text().splitlines()
            ] == list(range(1000, 26001, 1000))
            if old:
                assert sha(folder / "final.pt") == r.final_sha256
            elapsed = None if old else float((folder / "elapsed").read_text())
            manifest.append(
                [
                    a,
                    s,
                    elapsed,
                    sha(folder / "final.pt"),
                    *[
                        sha(p / f)
                        for p in (folder, dense)
                        for f in ("errors.npz", "by_origin.csv")
                    ],
                ]
            )
            scores = []
            for p, densities in [(folder, [10, 20, 40]), (dense, [60, 80])]:
                x = np.load(p / "errors.npz")
                np.testing.assert_array_equal(x["origins"], ref["origins"])
                assert np.all(np.isfinite(x["errors"]) == np.isfinite(ref["errors"][0]))
                df = pd.read_csv(p / "by_origin.csv")
                assert len(df) == len(densities) * 3 * 180 * 8
                for j, d in enumerate(densities):
                    sl = slice(j, None, len(densities))
                    names = [f"{k}_{d/100}" for k in [20261210, 20261211, 20261212]]
                    assert list(x["layouts"][sl]) == names
                    e = x["errors"][sl]
                    h = macro(e)
                    for k, y in enumerate(e):
                        l = macro(y[None])
                        bylayout.append([a, s, names[k], l[0], l[1:].mean(), l[6]])
                    z = (
                        df[df.layout.isin(names)]
                        .groupby("metric")
                        .sum(numeric_only=True)
                    )

                    def rate(tag, key):
                        return z.loc[tag, key] / z.loc[tag, "count"]

                    summary.append(
                        [
                            a,
                            s,
                            d,
                            *h,
                            h[1:].mean(),
                            rate("marginal6", "crps"),
                            rate("marginal6", "coverage90"),
                            rate("marginal6", "ellipse95_or_width"),
                            rate("space_full", "crps"),
                            rate("time_full", "crps"),
                            rate("time_full", "ellipse95_or_width"),
                        ]
                    )
                    scores.append(bootstrap(e))
            blocks.setdefault(a, []).append(np.mean(scores, 0))

    def save(f, cols, rows):
        d = pd.DataFrame(rows, columns=cols.split())
        d.to_csv(here / f, index=False, float_format="%.7f")
        return d

    save(
        "manifest.csv",
        "model seed seconds weights low_errors low_prob dense_errors dense_prob",
        manifest,
    )
    save("layouts.csv", "model seed layout h0 mean1_6 h6", bylayout)
    d = save(
        "scores.csv",
        "model seed percent h0 h1 h2 h3 h4 h5 h6 mean1_6 crps6 coverage90 width90 space_crps time_crps ellipse95",
        summary,
    )
    assert d.notna().all().all()
    table = (
        d.drop(columns=["seed", "percent"])
        .groupby("model")
        .mean()
        .sort_values("mean1_6")
    )
    for key, val in arms.items():
        assert abs(table.loc[key, "mean1_6"] - val) < 1e-6
    table.to_csv(here / "ranking.csv", float_format="%.7f")
    print(
        table[
            ["h0", "mean1_6", "h6", "crps6", "coverage90", "space_crps", "time_crps"]
        ].round(5)
    )
    rows = []
    for name in blocks:
        for other in dict.fromkeys(
            ["baseline", table.index[0], "fixed", "wide", name.removeprefix("lag")]
        ):
            if other == name:
                continue
            diff = np.array(blocks[name]) - np.array(blocks[other])
            for j, key in enumerate(["h0", "mean1_6", "h6", "delta6"]):
                x = diff[:, :, j].mean(0)
                rows.append(
                    [
                        name,
                        other,
                        key,
                        x[0],
                        *np.quantile(x[1:], [0.025, 0.975]),
                        *diff[:, 0, j],
                    ]
                )
    save("pairs.csv", "model ref score difference lo hi seed17 seed42", rows)
    files = [
        here / f
        for f in [
            "encoders.py",
            "run45.py",
            "extended.py",
            "control.py",
            "memory.py",
            "rank.py",
        ]
    ]
    (here / "sources.json").write_text(
        json.dumps({p.name: sha(p) for p in files}, indent=2) + "\n"
    )


if __name__ == "__main__":
    rank()
