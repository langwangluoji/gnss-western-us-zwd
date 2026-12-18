"""Paired evaluation, using common origin blocks across all five densities."""

import pandas as pd, numpy as np, sys, hashlib, json
from pathlib import Path

here = Path(__file__).resolve().parent
v = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v))
from report import macro, bootstrap, root

old = root / "v48_joint"
prev = here.parent / "20261217_v48_joint"
out = root / "v50_state"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(rows, name, cols):
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(here / name, index=False, float_format="%.7f")
    return df


def main():
    runs = pd.read_csv(v / "runs.csv")
    ref = np.load(root / "v40_evolution/blind_17/errors.npz")
    assert min(ref["origins"]) >= 429528 and max(ref["origins"]) + 6 < 438288
    rows = []
    files = []
    blocks = {}
    counts = {}
    arms = ["temporal", "joint", "fixed", "filter", "transport", "coupled"]
    assert (out / "wrapper").read_text() == hashlib.sha256(
        (here / "state.py").read_bytes()
        + (prev / "joint.py").read_bytes()
        + (here.parent / "20261216_v45_temporal/encoders.py").read_bytes()
    ).hexdigest()
    assert (out / "coupled_wrapper").read_text() == hashlib.sha256(
        (here / "couple.py").read_bytes()
        + (here / "state.py").read_bytes()
        + (prev / "joint.py").read_bytes()
        + (here.parent / "20261216_v45_temporal/encoders.py").read_bytes()
    ).hexdigest()
    for a in arms:
        for s in [17, 42]:
            folder = (old if a in ("temporal", "joint") else out) / f"{a}_{s}"
            dense = folder / "dense"
            meta = runs[(runs.arm == "blind") & (runs.seed == s)].iloc[0]
            assert (folder / "done").read_text() == meta.code_sha256
            if a in ("temporal", "joint"):
                base = (
                    pd.read_csv(prev / "manifest.csv")
                    .set_index(["arm", "seed"])
                    .loc[(a, s)]
                )
                assert sha(folder / "final.pt") == base.weights
                for prefix, path in [("low", folder), ("dense", dense)]:
                    assert sha(path / "errors.npz") == base[prefix + "_errors"]
                    assert sha(path / "by_origin.csv") == base[prefix + "_prob"]
            assert [
                json.loads(q)["step"]
                for q in (folder / "log.jsonl").read_text().splitlines()
            ] == list(range(1000, 26001, 1000))
            files.append(
                [
                    a,
                    s,
                    None if a == "base" else float((folder / "seconds").read_text()),
                    sha(folder / "final.pt"),
                    *[
                        sha(p / f)
                        for p in [folder, dense]
                        for f in ["errors.npz", "by_origin.csv"]
                    ],
                ]
            )
            vals = []
            for path, pcts in [(folder, [10, 20, 40]), (dense, [60, 80])]:
                e = np.load(path / "errors.npz")
                np.testing.assert_array_equal(e["origins"], ref["origins"])
                assert np.all(np.isfinite(e["errors"]) == np.isfinite(ref["errors"][0]))
                df = pd.read_csv(path / "by_origin.csv")
                assert len(df) == len(pcts) * 3 * 180 * 8
                for j, d in enumerate(pcts):
                    layout = [f"{k}_{d/100}" for k in [20261210, 20261211, 20261212]]
                    assert list(e["layouts"][j :: len(pcts)]) == layout
                    err = e["errors"][j :: len(pcts)]
                    h = macro(err)
                    vals.append(bootstrap(err))
                    z = df[df.layout.isin(layout)]
                    assert z[["layout", "metric", "origin", "count"]].equals(
                        counts.setdefault(d, z[["layout", "metric", "origin", "count"]])
                    )
                    table = z.groupby("metric").sum(numeric_only=True)

                    def rate(m, k):
                        return table.loc[m, k] / table.loc[m, "count"]

                    rows.append(
                        [
                            a,
                            s,
                            d,
                            *h,
                            h[1:].mean(),
                            *[
                                rate(m, k)
                                for m in [
                                    "marginal0",
                                    "marginal6",
                                    "space_full",
                                    "time_full",
                                    "cross_full",
                                ]
                                for k in ["crps", "coverage90", "ellipse95_or_width"]
                            ],
                        ]
                    )
            blocks[a, s] = np.mean(vals, 0)
    save(
        files,
        "manifest.csv",
        "arm seed seconds weights low_errors low_prob dense_errors dense_prob",
    )
    frame = save(
        rows,
        "scores.csv",
        "arm seed percent h0 h1 h2 h3 h4 h5 h6 mean1_6 crps0 cov0 width0 crps6 cov6 width6 space_crps space_cov space_ellipse time_crps time_cov time_ellipse cross_crps cross_cov cross_ellipse",
    )
    assert frame.notna().all().all()
    score = (
        frame.drop(columns=["seed", "percent"])
        .groupby("arm")
        .mean()
        .sort_values("mean1_6")
    )
    score.to_csv(here / "summary.csv", float_format="%.7f")
    print(score.round(5).to_string())
    pairs = []
    for i, a in enumerate(arms):
        for b in arms[:i]:
            delta = np.stack([blocks[a, s] - blocks[b, s] for s in [17, 42]])
            for j, key in enumerate(["h0", "mean1_6", "h6", "delta6"]):
                m = delta[:, :, j].mean(0)
                pairs.append(
                    [
                        a,
                        b,
                        key,
                        *delta[:, 0, j],
                        m[0],
                        *np.quantile(m[1:], [0.025, 0.975]),
                    ]
                )
    save(pairs, "pairs.csv", "arm ref metric seed17 seed42 diff lo hi")


if __name__ == "__main__":
    main()
