"""Render paired contrasts, in mm. The x axis indexes discrete interventions."""

from pathlib import Path
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
df = pd.read_csv(root / "window_pairs.csv")
df = df[df.lead == "future"]
fig, axs = plt.subplots(
    2, 2, figsize=(11, 6), layout="constrained", sharex=True, sharey=True
)
for ax, (label, sub) in zip(axs.flat, df.groupby("case")):
    ax.axhline(0, color="#273749", linewidth=0.85)
    for i, (m, title, c) in enumerate(
        [
            ("equal", "同窗口融合", "#bc5829"),
            ("split", "仅网络读取新增站历史的融合", "#007976"),
        ]
    ):
        z = sub[(sub.method == m) & (sub.ref == "direct")].sort_values("hours")
        x = np.arange(len(z)) + 0.12 * (2 * i - 1)
        ax.errorbar(
            x,
            z.delta,
            yerr=[z.delta - z.tlo, z.thi - z.delta],
            color=c,
            fmt="o-",
            capsize=2,
            markersize=4,
            label=title,
            lw=1.2,
        )
    a, b = label.split("_")
    ax.set_title(f"参考站覆盖率 {a}0% → {b}0%", loc="left")
    ax.set_xticks(range(len(z)), z.hours.astype(str))
    ax.grid(axis="y", alpha=0.2)
axs[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
fig.supylabel("融合减直接输入的未来平均 RMSE (mm)", fontsize=11)
fig.supxlabel("新增站可用历史窗口（小时，离散档位）", fontsize=11)
fig.savefig(root / "windows.png", dpi=125)
