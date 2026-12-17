from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

here = Path(__file__).parent
plt.rcParams["font.family"] = FontProperties(
    fname="C:/Windows/Fonts/msyh.ttc"
).get_name()
plt.rcParams["axes.unicode_minus"] = False
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]}
)
p = pd.concat(
    [pd.read_csv(here / name) for name in ["pairs.csv", "replay_pairs.csv"]]
).set_index(["arm", "ref", "metric"])
comparisons = [
    ("coupled", "joint", "v4.8 加入空间历史"),
    ("series", "one", "简化模型从 1 h 扩至 168 h"),
    ("field", "series", "简化模型加入方向差"),
    ("lag_scales", "lag_base", "v4.8 均值与尺度线性改正"),
    ("lag_scales", "lag_means", "均值改正加入预测尺度"),
]
for i, (arm, base, label) in enumerate(comparisons):
    row = p.loc[(arm, base, "mean1_6")]
    c = "#b24926" if row.lo > 0 else "#316982"
    ax.plot([row.lo, row.hi], [i, i], color=c, lw=2)
    ax.scatter([row["diff"]], [i], color=c, s=48)
ax.set_yticks(range(5), [v[2] for v in comparisons])
ax.invert_yaxis()
ax.set_title("逐项变化及配对 95% 区间")
ax.axvline(0, c="#656565", ls="--", lw=1)
ax.set_xlabel("未来 1–6 h 平均 RMSE 变化（mm）")
ax.margins(y=0.18)
d = (
    pd.read_csv(here / "strata.csv")
    .groupby(["stratum", "arm"])
    .mean(numeric_only=True)
    .mean1_6.unstack()
)
labels = ["近站", "远站", "沿海", "内陆", "低海拔", "高海拔"]
keys = ["near", "remote", "coast", "inland", "low", "high"]
for index, (arm, label, c) in enumerate(
    [("coupled", "空间历史", "#b24926"), ("lag_scales", "均值与尺度改正", "#316982")]
):
    bx.barh(
        np.arange(6) + (index - 0.5) * 0.37,
        (d[arm] - d.joint).loc[keys],
        height=0.34,
        label=label,
        color=c,
    )
bx.set_yticks(range(6), labels)
bx.invert_yaxis()
bx.axvline(0, c="#656565", lw=1)
bx.set_title("不同空间条件下相对 v4.8 的变化")
bx.set_xlabel("未来 1–6 h 平均 RMSE 变化（mm）")
bx.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False)
for a in [ax, bx]:
    a.spines[["top", "right", "left"]].set_visible(False)
    a.grid(axis="x", alpha=0.18)
fig.suptitle("v4.9   |   2019 开发集，负值代表误差降低", fontsize=15)
fig.tight_layout()
fig.savefig(here / "memory.png", dpi=115)
