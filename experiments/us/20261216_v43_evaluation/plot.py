from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)
here = Path(__file__).parent
d = pd.read_csv(here / "scores.csv")
d = d[(d.seed == "avg") & (d.density == 20)]
b = pd.read_csv(here / "coverage6.csv")
keys = [
    "all",
    "DJF",
    "MAM",
    "JJA",
    "SON",
    "coast_low",
    "nearest_high",
    "relief_high",
    "stale",
]
labels = [
    "全部",
    "冬季",
    "春季",
    "夏季",
    "秋季",
    "距海岸 < 50 km",
    "最近参考站 ≥ 50 km",
    "局地起伏 ≥ 100 m",
    "最近 1 h 缺测，有更早记录",
]
fig, axes = plt.subplots(
    2, 2, figsize=(12, 7.5), layout="constrained", width_ratios=[1, 1.2]
)
for (a, c), model, title, col in zip(
    axes,
    ["blind", "robustphysics"],
    ["无本站历史", "允许本站历史"],
    ["#375b91", "#08796b"],
):
    z = d[(d.model == model) & (d.group == "all")].sort_values("lead")
    a.plot(z.lead, z.rmse, "o-", color=col, lw=2)
    for x, y in zip(z.lead, z.rmse):
        a.text(x, y + 0.38, f"{y:.2f}", ha="center", color=col, fontsize=9)
    a.set(
        title=title + " · 各时效站宏 RMSE",
        ylim=(4, 16),
        ylabel="RMSE（mm）",
        xlabel="时效（小时）",
        xticks=range(7),
    )
    a.grid(axis="y", alpha=0.2)
    sub = (
        d[(d.model == model) & (d.lead == 6)]
        .merge(b, on=["model", "density", "group"])
        .set_index("group")
        .loc[keys]
    )
    y = np.arange(len(keys))
    c.hlines(y, sub.lower * 100, sub.upper * 100, color=col, lw=2)
    c.scatter(sub.cov90 * 100, y, color=col, s=24)
    c.axvline(90, color="#b15b29", ls="--", lw=1.4)
    c.set(
        yticks=y,
        yticklabels=labels,
        title=title + " · 第 6 小时 90% 区间覆盖率",
        xlabel="覆盖率（%）及 95% 时间块重采样区间",
        xlim=(79, 95),
    )
    c.invert_yaxis()
    c.grid(axis="x", alpha=0.16)
fig.suptitle(
    "西部 GNSS 站网 ZWD 预报   |   2019 开发集 · 20% 参考站布局 · 双种子均值",
    fontsize=15,
)
fig.savefig(here / "evaluation.png", dpi=160)
