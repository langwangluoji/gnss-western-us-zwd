"""Audit paired comparisons and visualize the scope of the development results."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
read = lambda name: pd.read_csv(here / (name + ".csv"))
a, b, c = map(read, ["summary", "pairs", "ellipses"])
t = read("training")
assert (t.groupby(["arm", "seed"]).step.max() == 11000).sum() == 6
assert len(c) == 450 and c.groupby(["seed", "layout", "kind"]).n.nunique().max() == 1
assert np.isfinite(c.select_dtypes("number")).all().all()
print(
    a.groupby("arm")[["h0", "h1", "future", "h6", "crps", "cov90", "km50"]]
    .mean()
    .to_string()
)
print(b[(b.density == 0) & (b.lead == "future")].to_string(index=False))
print(
    c.groupby(["kind", "arm"])[["nll", "copula", "coverage", "area"]].mean().to_string()
)
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
colors = ["#717a84", "#2864a0", "#ae6320", "#00816e"]
for i, (arm, label) in enumerate(
    zip(
        ["continue", "control", "static", "mobile"],
        ["v5.3", "原架构续训", "固定位置", "移动位置"],
    )
):
    f = a[a.arm == arm]
    ax[0].plot(f.density, f.h0, label=label, marker="o", color=colors[i])
    if i:
        g = b[
            (b.arm == arm)
            & (b.ref == "continue")
            & (b.lead == "future")
            & (b.density > 0)
        ]
        ax[1].plot(g.density, g.delta, marker="o", color=colors[i])
        h = (
            c[c.arm == arm]
            .groupby("kind")
            .coverage.mean()
            .loc[["time", "space", "cross"]]
        )
        ax[2].plot(range(3), h * 100, marker="o", color=colors[i])
ax[0].set(title="当前重建 RMSE（mm）", xlabel="参考站覆盖度（%）", xticks=f.density)
ax[1].set(
    title="未来 1–6 小时相对 v5.3 的差值（mm）",
    xlabel="参考站覆盖度（%）",
    xticks=f.density,
)
ax[1].axhline(0, ls="--", color="#777777")
ax[2].set(
    title="95% 误差椭圆实际覆盖率（%）",
    xticks=[0, 1, 2],
    xticklabels=["同站跨时", "邻站同时", "邻站跨时"],
)
ax[2].axhline(95, ls="--", color="#777777")
ax[0].legend(frameon=False)
for z in ax:
    z.grid(axis="y", alpha=0.16)
fig.savefig(here / "comparison.png", dpi=120)
