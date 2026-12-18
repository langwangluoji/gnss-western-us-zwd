from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
a = pd.read_csv(root / "summary.csv")
a = a[a.lead == "future"].groupby(["hours", "arm"]).rmse.mean().unstack()
for kind in ["simple", "pooled"]:
    a[kind] = pd.read_csv(root / (kind + ".csv")).groupby("hours").future.mean()
b = pd.read_csv(root / "pairs.csv")
b = b[(b.case == "all") & (b.lead == "future") & (b.hours == -1)]
fig, (ax, ax2) = plt.subplots(
    1, 2, figsize=(11, 4), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
)
for j, (k, name, color) in enumerate(
    [
        ("constant", "等权", "#9f5535"),
        ("simple", "两个权重", "#137a70"),
        ("no_geo", "自适应权重", "#395694"),
    ]
):
    ax.bar(
        np.arange(3) + (j - 1) * 0.24,
        a.direct_cal - a[k],
        width=0.23,
        color=color,
        label=name,
    )
ax.set_xticks(range(3), ["无历史", "6 小时", "336 小时"])
ax.set_ylabel("相对直接预测的 RMSE 降幅 (mm)")
ax.set_ylim(0, 0.17)
ax.set_title("新增站历史与预报收益", loc="left")
ax.legend(ncol=3, frameon=False, fontsize=9)
ax2.axvline(0, color="#828282", ls="--", lw=1)
names = []
for i, (m, r, title) in enumerate(
    [
        ("no_geo", "direct_cal", "自适应 − 直接"),
        ("no_geo", "constant", "自适应 − 等权"),
        ("no_geo", "simple", "自适应 − 两权重"),
        ("simple", "pooled", "两权重 − 单权重"),
        ("flow", "reverse", "正向 − 反向"),
    ]
):
    names.append(title)
    row = b[(b.arm == m) & (b.ref == r)].iloc[0]
    for j, (lo, hi, color, name) in enumerate(
        [
            (row.tlo, row.thi, "#395694", "时间块"),
            (row.slo, row.shi, "#137a70", "空间块"),
        ]
    ):
        ax2.errorbar(
            row.delta,
            -i + (j - 0.5) * 0.21,
            xerr=[[row.delta - lo], [hi - row.delta]],
            fmt="o",
            capsize=3,
            ms=4,
            color=color,
            label=name if not i else None,
        )
ax2.set_yticks(-np.arange(5), names)
ax2.set_xlabel("未来 1–6 小时平均 RMSE 差 (mm)")
ax2.set_title("配对差值与 95% 区间", loc="left")
ax2.legend(loc="lower left", frameon=False)
fig.savefig(root / "comparison.png", dpi=125)
