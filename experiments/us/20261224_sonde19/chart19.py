from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fetch import root

here = Path(__file__).resolve().parent
read = lambda name: pd.read_csv(here / (name + ".csv"))
s = read("scores").query("sample=='paired'")
p = read("stations").query("sample=='paired'")
d = pd.read_csv(root / "sonde19_matches.csv").query("paired")
mpl.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#B6C7CE",
        "axes.labelcolor": "#365267",
        "xtick.color": "#365267",
        "ytick.color": "#365267",
        "text.color": "#122F42",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.titlesize": 13,
        "font.size": 10,
        "svg.fonttype": "path",
    }
)
blue = "#12669A"
teal = "#008779"
red = "#B3542F"
gray = "#657786"
fig = plt.figure(figsize=(13, 8.6), facecolor="white")
fig.text(0.067, 0.946, "美国西部 GNSS 湿延迟模型与探空观测对照", size=20, weight="bold")
fig.text(
    0.067,
    0.905,
    "2019 年   /   10 个探空站   /   5,878 条共同记录   /   20% 参考站覆盖度   /   名义 UTC 时刻",
    size=11,
    color=gray,
)
gs = fig.add_gridspec(
    2,
    2,
    left=0.075,
    right=0.96,
    top=0.81,
    bottom=0.115,
    wspace=0.27,
    hspace=0.51,
    width_ratios=[1, 1.18],
)
ax = fig.add_subplot(gs[0, 0])
for name, label, color in [
    ("kriging", "克里金持续", gray),
    ("persist", "模型起报值持续", red),
    ("control", "模型预报", teal),
]:
    f = s[s.arm == name]
    ax.plot(f.h, f.macro, "o-", lw=2.1, ms=5, label=label, color=color)
    ax.text(
        6.15,
        f.macro.iloc[-1],
        f"{f.macro.iloc[-1]:.2f}",
        color=color,
        va="center",
        weight="bold",
    )
ax.set(
    xlim=(-0.15, 6.9),
    ylim=(10, 18.1),
    xticks=range(7),
    xlabel="相对名义观测时间的提前量（h）",
    ylabel="站宏 RMSE（mm）",
)
ax.set_title("A   提前 6 小时，模型比起报值持续低 2.37 mm", loc="left")
ax.grid(axis="y", alpha=0.18)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax = fig.add_subplot(gs[:, 1])
j = (
    p[p.h == 6]
    .pivot(index="site", columns="arm", values="micro")
    .sort_values("control")
)
yy = np.arange(len(j))
ax.hlines(yy, j.control, j.kriging, color="#D5E2E7", lw=3, zorder=0)
for name, label, c, marker in [
    ("control", "模型预报", teal, "o"),
    ("persist", "模型起报值持续", red, "^"),
    ("kriging", "克里金持续", gray, "s"),
]:
    ax.scatter(j[name], yy, c=c, s=46, label=label, marker=marker)
ax.set(
    yticks=yy,
    yticklabels=[str(x[-5:]) for x in j.index],
    ylim=(10, -1),
    xlim=(9.7, 23.9),
    xticks=range(10, 23, 2),
    xlabel="提前 6 小时的逐站 RMSE（mm）",
)
ax.grid(axis="x", alpha=0.19)
ax.set_title("B   10 个站的 6 小时预报误差都低于两种持续预报", loc="left")
ax.legend(
    frameon=False,
    ncol=3,
    loc="lower left",
    fontsize=9,
    columnspacing=0.65,
    handletextpad=0.25,
    borderaxespad=0.1,
)
for i, site in enumerate(j.index):
    ax.text(
        23.55, i, str(p[p.site == site].n.iloc[0]), va="center", ha="right", color=gray
    )
ax.text(23.55, -0.65, "记录数", ha="right", size=9, color=gray)
ax = fig.add_subplot(gs[1, 0])
ax.set_title("C   探空 ZWD 较大时，模型平均低估", loc="left")
f = read("strata").query("arm=='control' and kind=='ZWD_mm'")
for h, label, offset, c in [(0, "当前", -0.18, blue), (6, "提前 6 小时", 0.18, teal)]:
    v = f[f.h == h].set_index("value").loc[["<70", "70-140", ">=140"]].bias
    b = ax.bar(np.arange(3) + offset, v, 0.32, color=c, label=label)
    ax.bar_label(b, fmt="%+.2f", padding=3, color=c, size=9)
ax.axhline(0, color="#AABCC5", lw=0.8)
ax.set(
    xticks=range(3),
    xticklabels=["< 70", "70 至 < 140", "≥ 140"],
    ylim=(-13.5, 6.3),
    ylabel="平均偏差（mm）",
    xlabel="按探空 ZWD 分组（mm）",
)
ax.legend(loc="lower left", frameon=False)
fig.text(
    0.067,
    0.031,
    "每个布局、种子分别评分后等权平均。偏差为模型减探空。按观测值分组的偏差受条件抽样影响。站号为本地文件名末五位。",
    size=9,
    color=gray,
)
assert (
    (j.control < j.persist).all() and (j.control < j.kriging).all() and len(d) == 5878
)
fig.savefig(here / "results.png", dpi=145)
fig.savefig(root / "results.svg")
fig.savefig(root / "preview.png", dpi=78)
