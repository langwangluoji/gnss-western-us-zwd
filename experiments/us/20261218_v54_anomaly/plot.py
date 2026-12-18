from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    }
)
a = pd.read_csv(p / "dev.csv")
b = pd.read_csv(p / "tails.csv")
fig, (ax, ay) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
for key, label, color in [
    ("reverse", "东西互换", "#bf5537"),
    ("local", "局地", "#777777"),
    ("both", "东西双侧", "#00796b"),
    ("full", "完整预报", "#204776"),
]:
    row = (
        a[(a.task == "residual") & (a.arm == "raw")]
        if key == "full"
        else a[(a.task == "evolution") & (a.arm == key)]
    )
    ax.plot(
        range(1, 7),
        row[[f"h{i}" for i in range(1, 7)]].mean(),
        marker="o",
        color=color,
        label=label,
    )
ax.set(
    xlabel="预报时效（小时）", ylabel="站宏 RMSE（mm）", title="当前重建起报与完整预报"
)
for law, label, color in [
    ("normal", "高斯", "#777777"),
    ("student", "等方差 t", "#00796b"),
]:
    v = b[(b.lead > 0) & (b.law == law)].groupby("density").cover99.mean() * 100
    ay.plot(v.index, v, marker="o", color=color, label=label)
ay.axhline(99, ls="--", color="#bf5537")
ay.set(
    xticks=v.index,
    xlabel="参考站覆盖度（%）",
    ylabel="实际覆盖率（%）",
    title="完整预报的 99% 预测区间",
)
for f in (ax, ay):
    f.legend(frameon=False)
    f.grid(axis="y", alpha=0.16)
fig.savefig(p / "comparison.png", dpi=130)
