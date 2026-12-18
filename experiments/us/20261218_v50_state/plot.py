from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
from matplotlib.font_manager import FontProperties

here = Path(__file__).parent
plt.rcParams["font.family"] = FontProperties(
    fname="C:/Windows/Fonts/msyh.ttc"
).get_name()
plt.rcParams["axes.unicode_minus"] = False
d = pd.read_csv(here / "summary.csv").set_index("arm")
gap = pd.read_csv(here / "gap3.csv").groupby("arm").mean(numeric_only=True)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
cols = ["h" + str(i) for i in range(7)]
colors = ["#827985", "#148075", "#c37624", "#584393"]
for arm, label, c in zip(
    ["temporal", "filter", "transport", "coupled"],
    ["原单次起报", "自适应滤波", "定向输送", "定向输送＋跨起报更新"],
    colors,
):
    a.plot(
        range(7),
        d.loc[arm, cols] - d.loc["joint", cols],
        "o-",
        label=label,
        color=c,
        ms=4,
    )
a.axhline(0, ls="--", lw=1, c="black")
a.set_xlabel("预报时效（小时）")
a.set_ylabel("相对 v4.8 联合模型的 RMSE 差（mm）")
a.set_title("常规观测  |  负值表示误差降低")
a.legend(frameon=False, fontsize=9)
vals = gap.loc[["early", "joint", "filter", "transport", "coupled"], "mean1_3"]
bars = b.barh(
    ["沿用断测前预报", "v4.8 重新起报", "自适应滤波", "定向输送", "输送＋跨起报"],
    vals,
    color=["#294b69", colors[0], *colors[1:]],
)
b.bar_label(bars, fmt="%.3f", padding=4)
b.set_xlim(0, 16.7)
b.invert_yaxis()
b.set_title("全网缺测 3 小时  |  相同有效时刻")
b.set_xlabel("未来 1–3 小时平均 RMSE（mm）")
for ax in [a, b]:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
a.grid(axis="y", alpha=0.2)
b.grid(axis="x", alpha=0.2)
fig.suptitle("v5.0   |   2019 开发集，五档站网与双种子等权平均", fontsize=14)
fig.tight_layout()
fig.savefig(here / "state.png", dpi=120)
