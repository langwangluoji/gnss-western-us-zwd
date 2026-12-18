from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(11, 4.2))
for i, sub in enumerate([root / "evolution", root]):
    a = pd.read_csv(sub / "pairs.csv")
    a = a[(a.density == 0) & (a.arm == "ray") & (a.lead == "future")].set_index("ref")
    ax = axes[i]
    ax.axvline(0, color="#385068", ls="--", lw=1)
    labels = []
    for j, (ref, title) in enumerate(
        [
            ("base", ["当前值持续", "原 v4.8 预报"][i]),
            ("local", "只读本地"),
            ("fixed", "固定位置"),
            ("twist", "扭转历史路径"),
            ("uniform", "九路等权"),
            ("reverse", "同权重反转方向"),
        ]
    ):
        row = a.loc[ref]
        labels.append(title)
        for k, (lo, hi, color, name) in enumerate(
            [
                (row.tlo, row.thi, "#066d6c", "时间块"),
                (row.slo, row.shi, "#af4c24", "空间块"),
            ]
        ):
            ax.errorbar(
                row.delta,
                -j + (k - 0.5) * 0.24,
                xerr=[[row.delta - lo], [hi - row.delta]],
                fmt="o",
                capsize=3,
                color=color,
                ms=4,
                label=name if not j else None,
            )
    ax.set_yticks(-np.arange(6), labels)
    ax.set_ylim(-5.55, 0.55)
    ax.set_title(["从当前重建起报", "改正已有完整预报"][i], loc="left")
    ax.grid(axis="y", alpha=0.13)
    if i:
        ax.legend(
            frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9
        )
fig.supxlabel(
    "连续回溯查询减对照的未来 1–6 小时平均 RMSE（mm），负值代表改善", fontsize=11
)
fig.savefig(root / "comparison.png", dpi=120)
