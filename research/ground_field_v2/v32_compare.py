"""Matched Space reference, endpoint and station-pair metrics, and paired contrasts."""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from v32_prepare import CACHE, ROOT, CFG, Path
from scipy.spatial.distance import cdist

OUT = Path("experiments/us/20261214_v32")


def macro(e):
    count = np.isfinite(e).sum(0)
    return np.sqrt(np.nansum(e**2, 0)[count > 0] / count[count > 0]).mean()


def reference():
    keys = [k for k in CFG["split"]["layouts"] if k.endswith("_0.2")]
    rows = []
    for seed in (17, 42):
        a = np.load(
            ROOT / f"tongji_v3/formal_01/checkpoints/space_off_mean_{seed}/errors.npz"
        )
        assert np.array_equal(a["origins"], CFG["origins"])
        for k, key in enumerate(keys):
            b = np.load(CACHE / f"block{k+6}.npz")
            x = b["query"][:, :2] * 1000
            d = cdist(x, x)
            err = a["errors"][list(a["layouts"]).index(key)]
            assert np.array_equal(np.isfinite(err), np.isfinite(b["y"]))
            for h in range(7):
                e = err[..., h]
                row = dict(model="Space", seed=seed, layout=k, h=h, site=macro(e))
                for name, mask in [
                    ("near", (d > 0) & (d < 10)),
                    ("mid", (d >= 10) & (d < 50)),
                ]:
                    i, j = np.where(np.triu(mask, 1))
                    row[name] = macro(e[:, i] - e[:, j])
                    row[name + "_common"] = macro((e[:, i] + e[:, j]) / 2)
                rows.append(row)
    return pd.DataFrame(rows)


def summary():
    ref = reference()
    ref.to_csv(OUT / "reference.csv", index=False)
    df = pd.concat(
        [
            ref,
            pd.read_csv(OUT / "scores.csv"),
            pd.read_csv(OUT / "extra.csv"),
            pd.read_csv(OUT / "checks.csv"),
        ]
    )
    assert (
        len(df) == 10 * 2 * 3 * 7
        and not df.duplicated(["model", "seed", "layout", "h"]).any()
    )
    metrics = ["site", "near", "near_common", "mid", "mid_common"]
    assert np.isfinite(df[metrics]).all().all()
    s = df.groupby(["model", "h"])[metrics].mean()
    s.to_csv(OUT / "summary.csv")
    print(s.loc[(slice(None), [0, 6]), :].round(4))
    rows = []
    for a, b in [
        ("split", "single"),
        ("tp", "split"),
        ("gnss_memory", "split"),
        ("memory", "tp"),
        ("memory", "gnss_memory"),
        ("full", "memory"),
        ("terrain", "tp"),
        ("full", "terrain"),
        ("gnss_memory", "local_memory"),
        ("day_memory", "gnss_memory"),
        ("local_memory", "single"),
    ]:
        for h in [0, 6]:
            for metric in metrics:
                wide = df.query("h==@h").pivot(
                    index=["seed", "layout"], columns="model", values=metric
                )
                d = wide[a] - wide[b]
                rows.append(
                    dict(
                        model=a,
                        ref=b,
                        h=h,
                        metric=metric,
                        delta=d.mean(),
                        seed17=d.loc[17].mean(),
                        seed42=d.loc[42].mean(),
                        wins=(d < 0).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "contrasts.csv", index=False)
    hist = pd.read_csv(OUT / "history.csv")
    assert len(hist) == 240
    orig = hist.query("history==720").merge(
        df, on=["model", "seed", "layout", "h"], validate="one_to_one"
    )
    np.testing.assert_allclose(orig.macro, orig.site, atol=1e-5)
    print(hist.groupby(["model", "h", "history"]).macro.mean().unstack().round(4))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    names = {
        "single": "Local control",
        "split": "Two scales",
        "gnss_memory": "GNSS memory",
        "day_memory": "GNSS memory (24 h)",
        "full": "Full + DEM",
        "Space": "Space (reference)",
    }
    colors = ["#9a9faa", "#ae6908", "#0e787d", "#3656a4", "#a44161", "#192937"]
    for ax, m, title in zip(
        axes,
        metrics[:3],
        ["Single site", "Difference (<10 km)", "Common error (<10 km)"],
    ):
        for (k, label), color in zip(names.items(), colors):
            ax.plot(
                range(7),
                s.loc[k, m],
                marker="o",
                ms=3,
                color=color,
                label=label,
                ls="--" if k == "Space" else "-",
            )
        ax.set_title(title)
        ax.set_xlabel("Lead (h)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Macro RMSE (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "2019 development sites   /   20% density   /   two seeds", weight="bold"
    )
    fig.savefig(OUT / "screen.png", dpi=170)


if __name__ == "__main__":
    summary()
