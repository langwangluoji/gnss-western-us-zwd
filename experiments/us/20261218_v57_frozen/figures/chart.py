import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

p = Path(__file__).resolve().parents[1]
a = pd.read_csv(p / "scores.csv")
j = pd.read_csv(p / "joint.csv")
b = pd.read_csv(p / "paired.csv")
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)
fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.9), layout="constrained")
colors = ["#236798", "#068476", "#bf592c"]
for i, (k, name) in enumerate([("h0", "当前"), ("h1", "+1 h"), ("h6", "+6 h")]):
    v = a[a.arm == "control"].groupby("density")[k].mean()
    ax[0].plot(v.index, v, marker="o", label=name, color=colors[i])
ax[0].set(xticks=v.index, title="v5.6 站宏 RMSE（mm）", xlabel="参考站覆盖度（%）")
ax[0].legend(frameon=False)
v = b[b.lead == "future"].iloc[:5]
h = a[a.density == 20].groupby("arm").future.mean()
for i, r in enumerate(v.itertuples()):
    ax[1].plot([r.low, r.high], [i, i], color=colors[0])
    ax[1].scatter([h[r.arm] - h[r.reference]], [i], color=colors[1], zorder=3)
ax[1].axvline(0, color="gray", ls="--")
ax[1].set(
    yticks=range(5),
    yticklabels=[
        "自适应窗口",
        "辅助监督",
        "图更新与反馈",
        "协方差条件更新",
        "主干续训",
    ],
    title="20% 站网逐步增量与 95% 区间",
    xlabel="相邻两步未来 RMSE 差（mm）",
)
ax[1].invert_yaxis()
for i, (k, name) in enumerate([("normal", "高斯"), ("student", "联合 t")]):
    v = j[j.law == k].groupby("kind").coverage.mean().loc[["time", "space", "cross"]]
    ax[2].scatter(range(3), 100 * v, label=name, color=colors[i])
ax[2].axhline(95, color="gray", ls="--")
ax[2].set(
    xticks=range(3),
    xticklabels=["同站跨时", "邻站同时", "邻站跨时"],
    title="95% 误差椭圆覆盖率（%）",
    ylim=(91.8, 98.4),
)
ax[2].legend(frameon=False, ncol=2)
for z in ax:
    z.grid(axis="y", alpha=0.15)
fig.savefig(p / "results.png", dpi=115)
