"""Paired nested-density scores and matched training regime differences."""

import csv, json, sys, hashlib
from pathlib import Path
import pandas as pd, numpy as np

here = Path(__file__).resolve().parent
v = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v))
from report import root, macro, bootstrap

out = root / "v44_density"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


wrapper = hashlib.sha256(
    (here / "density.py").read_bytes() + (v / "outages.py").read_bytes()
).hexdigest()
assert (out / "wrapper.txt").read_text() == wrapper
old = pd.read_csv(v / "runs.csv")
scores = []
blocks = {}
manifest = []
rows = []
config = []
lay = []
ref = np.load(root / "v40_evolution/blind_17/errors.npz")
assert ref["origins"].min() >= 429528 and ref["origins"].max() + 6 < 438288
for seed in (17, 42):
    draws = json.loads((out / f"sampling_{seed}.json").read_text())
    assert sum(z[0] for z in draws.values()) == 52000
    for k, vals in draws.items():
        config.append([seed, k, *vals])
for arm in ["robustphysics", "blind"]:
    for mode in ["original", "mixed"]:
        for seed in [17, 42]:
            name = f"{arm}_{seed}"
            base = (root / "v40_evolution" if mode == "original" else out) / name
            dense = out / f"{mode}_{name}"
            src = old[(old.arm == arm) & (old.seed == seed)].iloc[0]
            assert (base / "done").read_text() == src.code_sha256
            assert [
                json.loads(r)["step"]
                for r in (base / "log.jsonl").read_text().splitlines()
            ] == list(range(1000, 26001, 1000))
            if mode == "original":
                assert (
                    sha(base / "final.pt") == src.final_sha256
                    and sha(base / "errors.npz") == src.error_sha256
                )
            manifest.append(
                [
                    arm,
                    mode,
                    seed,
                    src.code_sha256,
                    wrapper,
                    sha(base / "final.pt"),
                    *[
                        sha(p / f)
                        for p in (base, dense)
                        for f in ("errors.npz", "by_origin.csv")
                    ],
                ]
            )
            for p, pcts in [(base, [10, 20, 40]), (dense, [60, 80])]:
                a = np.load(p / "errors.npz")
                assert np.array_equal(a["origins"], ref["origins"])
                df = pd.read_csv(p / "by_origin.csv")
                assert len(df) == len(pcts) * 3 * 180 * 8
                for j, pct in enumerate(pcts):
                    names = [f"{i}_{pct/100}" for i in (20261210, 20261211, 20261212)]
                    assert list(a["layouts"][j :: len(pcts)]) == names
                    x = a["errors"][j :: len(pcts)]
                    assert np.all(np.isfinite(x) == np.isfinite(ref["errors"][0]))
                    blocks.setdefault((arm, mode, pct), []).append(bootstrap(x))
                    for k, y in enumerate(x):
                        z = macro(y[None])
                        lay.append(
                            [arm, mode, seed, pct, names[k], z[0], z[1:].mean(), z[6]]
                        )
                    h = macro(x)
                    t = (
                        df[df.layout.isin(names)]
                        .groupby("metric")
                        .sum(numeric_only=True)
                    )

                    def rate(tag, key):
                        return t.loc[tag, key] / t.loc[tag, "count"]

                    scores.append(
                        [
                            arm,
                            mode,
                            seed,
                            pct,
                            *h,
                            h[1:].mean(),
                            np.nanmean(x[..., 6]),
                            rate("marginal6", "crps"),
                            rate("marginal6", "coverage90"),
                            rate("marginal6", "ellipse95_or_width"),
                            rate("space_full", "crps"),
                            rate("time_full", "crps"),
                            rate("time_full", "ellipse95_or_width"),
                        ]
                    )
for (arm, mode, pct), vals in blocks.items():
    refs = []
    if mode == "mixed":
        refs.append(("original", pct))
    if pct == 60:
        refs.append((mode, 40))
    if pct == 80:
        refs.extend([(mode, 60), (mode, 40)])
    for m, k in refs:
        d = np.mean(vals, 0) - np.mean(blocks[arm, m, k], 0)
        for j, metric in enumerate(["h0", "mean1_6", "h6", "delta6"]):
            rows.append(
                [
                    arm,
                    mode,
                    pct,
                    m,
                    k,
                    metric,
                    d[0, j],
                    *np.quantile(d[1:, j], [0.025, 0.975]),
                ]
            )


def save(name, header, x):
    df = pd.DataFrame(x, columns=header.split())
    df.to_csv(here / (name + ".csv"), index=False, float_format="%.7f")
    return df


d = save(
    "seeds",
    "model training seed percent h0 h1 h2 h3 h4 h5 h6 mean1_6 bias6 crps6 cov90 width90 crps_space crps_time ellipse_time",
    scores,
)
summary = (
    d.drop(columns="seed")
    .groupby(["model", "training", "percent"])
    .mean()
    .reset_index()
)
summary.to_csv(here / "summary.csv", index=False, float_format="%.7f")
print(
    summary[["model", "training", "percent", "h0", "mean1_6", "h6", "cov90"]]
    .round(4)
    .to_string(index=False)
)
save("pairs", "model training percent ref_training ref_percent metric diff lo hi", rows)
save("sampling", "seed percent draws mean_before mean_after_hole", config)
save("layouts", "model training seed percent layout h0 mean1_6 h6", lay)
save(
    "manifest",
    "model training seed trainer_sha256 density_wrapper_sha256 weights_sha256 low_errors low_prob dense_errors dense_prob",
    manifest,
)
