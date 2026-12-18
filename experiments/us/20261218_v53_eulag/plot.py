"""Plot separate scales for continuation and the incremental architecture effect."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
df = pd.read_csv(root / "scores.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
cols = [f"h{i}" for i in range(7)]
a = df.groupby("arm")[cols].mean()
for ax in axes[:2]:
    ax.axhline(0, ls="--", lw=0.9, color="#64748b")
    ax.set_xticks(range(7))
    ax.set_xlabel("预报时效 (h)")
    ax.grid(axis="y", alpha=0.15)
for k, c in [(17, "#177a70"), (42, "#c76a39")]:
    b = df[df.seed == k].groupby("arm")[cols].mean()
    axes[0].plot(
        range(7),
        b.loc["continue"] - b.loc["base"],
        "o-",
        ms=4,
        color=c,
        label=f"种子 {k}",
    )
for k, c, label in [
    ("graph", "#457598", "站点图"),
    ("static", "#c76a39", "静止"),
    ("mobile", "#177a70", "移动"),
]:
    axes[1].plot(
        range(7),
        1000 * (a.loc[k] - a.loc["continue"]),
        "o-",
        ms=4,
        label=label,
        color=c,
    )
for i, (title, unit) in enumerate(
    [("原架构续训减原模型", "RMSE 差 (mm)"), ("新结构减相同步数续训", "RMSE 差 (μm)")]
):
    axes[i].set_title(title, loc="left")
    axes[i].set_ylabel(unit)
    axes[i].legend(frameon=False, fontsize=8, loc="best")
ax = axes[2]
z = pd.read_csv(root / "intervention.csv")
z = z[z.arm == "mobile"].groupby("mode").future_change.mean()
vals = z.loc[["off", "halt", "reverse"]].values * 1000
ax.barh([2, 1, 0], vals, color=["#457598", "#177a70", "#c76a39"], height=0.55)
ax.set_yticks([2, 1, 0], ["关闭分支", "停止位移", "反转位移"])
ax.set_xlim(0, vals.max() * 1.32)
for i, v in enumerate(vals):
    ax.text(v + 0.025 * vals.max(), 2 - i, f"{v:.2f}", va="center")
ax.set_title("干预后的预测变化", loc="left")
ax.set_xlabel("未来预测值的均方根变化 (μm)")
fig.savefig(root / "comparison.png", dpi=120)
