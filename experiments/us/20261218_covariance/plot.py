from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
p = pd.read_csv(root / "profile.csv")
for ax, h in zip(axes, [0, 6]):
    a = (
        p[(p.lead == h) & (p.lo < 2000)]
        .groupby(["method", "lo"])
        .mean(numeric_only=True)
    )
    for name, col, label, c in [
        ("original", "normalized", "经验矩", "#252d44"),
        ("original", "predicted", "原模型", "#c85b32"),
        ("pooled", "predicted", "局地化", "#00837f"),
    ]:
        y = a.loc[name]
        ax.plot((y.index + y.hi) / 2, y[col], ".-", label=label, color=c)
    ax.set(
        xscale="log",
        xlabel="距离分箱中点 (km)",
        ylim=(-0.08, 1),
        title=["当前重建", "6 小时预报"][h // 6],
    )
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("标准化误差的空间相关")
axes[0].legend(frameon=False)
ax = axes[-1]
u = pd.read_csv(root / "update_pairs.csv")
for tag, label, c, off in [
    ("cold", "仅当前值", "#00837f", -0.09),
    ("warm", "含历史", "#c85b32", 0.09),
]:
    a = u[
        (u.ref == "direct") & (u.lead == "future") & (u.condition == tag)
    ].sort_values("start")
    ax.errorbar(
        np.arange(4) + off,
        a["diff"],
        [a["diff"] - a.time_lo, a.time_hi - a["diff"]],
        fmt="o",
        capsize=4,
        label=label,
        color=c,
    )
ax.set_xticks(range(4), ["10→20", "20→40", "40→80", "60→80"])
ax.axhline(0, color="grey", ls="--")
ax.set(
    xlabel="参考站覆盖率变化 (%)",
    ylabel="局地化减直接输入 (mm)",
    title="未来 1–6 小时平均 RMSE 差",
)
ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
ax.set_ylim(-0.36, 0.47)
fig.savefig(root / "diagnosis.png", dpi=115)
