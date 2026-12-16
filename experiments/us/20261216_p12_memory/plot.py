from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

plt.rcParams.update(
    {
        "font.family": FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
        "axes.unicode_minus": False,
        "font.size": 10,
    }
)
p = Path(__file__).parent
r = pd.read_csv(p / "probability.csv")
r = r[(r.percent == 20) & (r.metric == "cross_full") & (r.seed == "avg")].set_index(
    "model"
)
order = ["dual24", "dual72", "dual168", "dual336", "dualshared", "dualauto"]
s = pd.read_csv(p / "matched.csv").set_index("arm").loc[order]
w = pd.read_csv(p / "weights.csv")
w = (
    w[w.arm == "dualauto"]
    .groupby("scene")[["w24", "w72", "w168", "w336"]]
    .mean()
    .loc[["all", "coast", "inland", "high", "low", "missing"]]
)
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.3))
fig.subplots_adjust(top=0.74, bottom=0.21, wspace=0.42, left=0.09, right=0.97)
fig.text(
    0.04,
    0.91,
    "参考站历史窗口如何影响 ZWD 预报？",
    weight="bold",
    fontsize=18,
    color="#123352",
)
fig.text(
    0.04,
    0.835,
    "2019 年开发集   /   20% 参考站布局   /   保留近期逐小时动态图   /   两个种子的评分均值",
    color="#345469",
)
for ax, title in [
    (a, "未来 1–6 小时平均站宏 RMSE（mm）"),
    (b, "各场景的自适应窗口平均权重"),
]:
    ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.set_ylim(5.5, -0.5)
y = np.arange(6)
a.grid(axis="x", color="#ddd")
a.set_yticks(
    y, ["24 小时", "72 小时", "168 小时", "336 小时", "全站共享", "按站自适应"]
)
for i, (v, c, label) in enumerate(
    [
        (r.loc[order, "mean1_6"], "#bd581b", "原早停选权"),
        (s.mean1_6, "#087d83", "同一步数复核"),
    ]
):
    a.scatter(v, y + (i - 0.5) * 0.22, label=label, color=c, s=45)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.105), ncol=2, frameon=False)
b.set_yticks(y, ["全部", "沿海", "内陆", "高海拔", "低海拔", "起报缺测"])
left = np.zeros(6)
for j, c in enumerate(["#066f73", "#49a5a7", "#f3cc78", "#c56529"]):
    v = w.iloc[:, j].values * 100
    b.barh(y, v, left=left, height=0.65, color=c, label=w.columns[j][1:] + " h")
    for i, q in enumerate(v):
        if q > 9:
            b.text(
                left[i] + q / 2,
                i,
                f"{q:.0f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
    left += v
b.set_xlim(0, 100)
b.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.105),
    ncol=4,
    frameon=False,
    fontsize=9,
    columnspacing=1,
)
fig.text(
    0.04,
    0.028,
    "同一步数复核按种子 17 和 42 分别统一到 26,000 步和 27,000 步。右图为窗口混合系数，不能直接解释为观测贡献率。",
    color="#345469",
    fontsize=9,
)
fig.savefig(p / "history.png", dpi=145)
