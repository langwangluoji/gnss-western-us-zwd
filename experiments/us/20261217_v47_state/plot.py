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
d = pd.read_csv(here / "pairs.csv")
names = ["direct", "state", "graph", "cov", "joint", "instant"]
labels = [
    "当前场改正",
    "跨时状态",
    "状态 + 邻站创新",
    "状态 + 协方差",
    "全部特征 + 递推",
    "全部特征单步更新",
]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharex=True)
for ax, key, title in zip(axes, ["h0", "mean1_6"], ["当前重建", "未来 1–6 小时平均"]):
    s = d[(d.ref == "base") & (d.metric == key)].set_index("arm").loc[names]
    y = np.arange(len(s))
    ax.hlines(y, -s.upper, -s.lower, color="#82a4bf", lw=2)
    ax.scatter(-s["diff"], y, color="#08796b", s=40)
    ax.axvline(0, color="#b5622d", ls="--")
    ax.set(
        yticks=y,
        yticklabels=labels,
        title=title,
        xlabel="站宏 RMSE 降低量（mm）",
        xlim=(-0.09, 0.13),
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
fig.suptitle(
    "无本站历史 · 五档站网等权 · 2019 开发集   |   正值为改善，横线为 95% 时间块区间"
)
fig.savefig(here / "updates.png", dpi=155)
