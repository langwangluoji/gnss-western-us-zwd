from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

here = Path(__file__).parent
font = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"] = font.get_name()
plt.rcParams["axes.unicode_minus"] = False
d = pd.read_csv(here / "scores.csv").groupby(["arm", "percent"]).mean()
fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
for ax, col, title in zip(
    axes, ["h0", "mean1_6", "h6"], ["当前重建", "未来 1–6 小时平均", "第 6 小时"]
):
    for arm, label, c in zip(
        ["temporal", "aux", "graph", "joint"],
        ["自适应时间编码", "增加辅助监督", "图更新", "图更新与协方差"],
        ["#6f7886", "#d47719", "#117a76", "#603e9a"],
    ):
        z = d.loc[arm, col] - d.loc["base", col]
        ax.plot(z.index, z.values, "o-", color=c, label=label, ms=5)
    ax.axhline(0, ls="--", color="black", lw=1)
    ax.grid(axis="y", alpha=0.2)
    ax.set_xticks(z.index)
    ax.set_xlabel("参考站比例（%）")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("相对无本站观测基线的 RMSE 差（mm）")
fig.suptitle("v4.8   |   2019 开发集，双种子平均，负值表示误差降低", fontsize=14)
fig.legend(
    *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
)
fig.tight_layout(rect=(0, 0.10, 1, 0.98))
fig.savefig(here / "changes.png", dpi=125)
