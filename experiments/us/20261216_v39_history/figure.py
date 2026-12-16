from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.font_manager import FontProperties

path = Path(__file__).parent
plt.rcParams.update(
    {
        "font.family": FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
        "axes.unicode_minus": False,
        "font.size": 10,
        "text.color": "#19344b",
        "axes.labelcolor": "#19344b",
        "xtick.color": "#375267",
        "ytick.color": "#375267",
    }
)
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
fig.subplots_adjust(
    left=0.08, right=0.96, top=0.81, bottom=0.11, hspace=0.55, wspace=0.27
)
fig.text(0.055, 0.936, "ZWD 场重建与概率预报", fontsize=20, weight="bold")
fig.text(
    0.055,
    0.89,
    "2019 年开发集   /   20% 条件站布局   /   前三图为种子 17、42 的评分均值",
    fontsize=11,
)
for a, title in zip(
    ax.flat,
    [
        "历史长度与第 6 小时误差",
        "90% 预测区间的实测覆盖率",
        "差值分布的连续分级概率评分（越低越好）",
        "同站当前与第 6 小时的 95% 预测误差椭圆",
    ],
):
    a.set_title(title, loc="left", pad=12, fontsize=12, weight="bold")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e1e8ed")
    a.set_axisbelow(True)
blue, orange = "#047d80", "#c36826"
s = pd.read_csv(path / "scores.csv")
r = s[(s.density == 20) & (s.seed == "avg")].set_index("model")
a = ax[0, 0]
hours = [1, 3, 6, 24, 72, 168]
v = r.loc[["h" + str(h) for h in hours], "h6"].values
a.plot(range(6), v, "o-", color=blue, lw=2)
for j, y in enumerate(v):
    a.text(j, y + 0.06, f"{y:.2f}", ha="center")
a.set(
    xticks=range(6),
    xticklabels=["当前", "3 h", "6 h", "24 h", "72 h", "168 h"],
    ylabel="站宏 RMSE（mm）",
    ylim=(13.8, 15.15),
    xlim=(-0.35, 5.35),
)
p = pd.read_csv(path / "probability.csv")
r = p[(p.model == "joint") & (p.percent == 20) & (p.seed == "avg")].set_index("metric")
for a, k, c in [(ax[0, 1], "coverage90", 100), (ax[1, 0], "crps", 1)]:
    for j, (suffix, label, col) in enumerate(
        [("independent", "忽略相关性", orange), ("full", "联合模型", blue)]
    ):
        vals = r.loc[["time_" + suffix, "space_" + suffix], k].values * c
        b = a.bar(
            np.arange(2) + 0.32 * (j - 0.5), vals, width=0.30, color=col, label=label
        )
        a.bar_label(b, fmt="%.1f" if c == 100 else "%.2f", padding=2)
    a.set(xticks=[0, 1], xticklabels=["六小时变化量", "第 6 小时邻站差值"])
    if c == 100:
        a.set_yticks([85, 90, 95, 100])
        a.axhline(90, ls="--", color="#344e62")
        a.set(ylim=(85, 102), ylabel="覆盖率（%）")
    else:
        a.set(ylim=(0, 9.5), ylabel="CRPS（mm）")
    a.legend(
        frameon=False, ncol=2, loc="upper left", fontsize=9, bbox_to_anchor=(0, 1.01)
    )
z = np.load("artifacts/ground_field_v2/p10_process/example.npz")
e = z["draws"][:, 0, [0, 6]] - z["mean"][0, [0, 6]]
s = z["sigma"][0, [0, 6]]
f = z["factor"][0, [0, 6]]
corr = f[0] @ f[1] + np.prod(z["rho"][0, 1:]) * np.sqrt(np.prod(1 - (f * f).sum(1)))
cov = np.outer(s, s) * np.array([[1, corr], [corr, 1]])
l, u = np.linalg.eigh(cov)
a = ax[1, 1]
a.scatter(*e.T, s=3, alpha=0.16, color=blue)
a.add_patch(
    Ellipse(
        (0, 0),
        *2 * np.sqrt(5.991465 * l[::-1]),
        angle=np.degrees(np.arctan2(*u[::-1, 1])),
        fill=False,
        color=blue,
        lw=2,
    )
)
a.add_patch(
    Ellipse((0, 0), *2 * np.sqrt(5.991465) * s, fill=False, color=orange, ls="--")
)
a.set(
    xlabel="当前误差（mm）",
    ylabel="第 6 小时误差（mm）",
    xlim=(-56, 56),
    ylim=(-50, 50),
    aspect="equal",
)
fig.text(
    0.055,
    0.023,
    "右下图为种子 17、首个开发起点与首个查询站的 2,000 次联合抽样。橙色虚线保留相同边际方差，设相关性为零。",
    fontsize=9,
)
fig.savefig(path / "results.png", dpi=145)
