from pathlib import Path
import pandas as pd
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
d = pd.read_csv(here / "summary.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
for arm, label, col in [
    ("blind", "无本站历史", "#365e98"),
    ("robustphysics", "允许本站历史", "#067969"),
]:
    m = d[(d.model == arm) & (d.training == "mixed")].set_index("percent")
    o = d[(d.model == arm) & (d.training == "original")].set_index("percent")
    a.plot(m.index, (o.mean1_6 - m.mean1_6), marker="o", color=col, label=label)
    b.plot(
        range(7),
        [(m.loc[40, f"h{j}"] - m.loc[80, f"h{j}"]) for j in range(7)],
        marker="o",
        color=col,
        label=label,
    )
a.set(
    title="同布局重训收益（原三档减新五档）",
    xlabel="参考站比例（%）",
    xticks=m.index,
    ylabel="未来 1–6 小时平均 RMSE 降低量（mm）",
)
b.set(
    title="同一五档模型的加密收益（40% 减 80%）",
    xlabel="预报时效（小时）",
    ylabel="各时效 RMSE 降低量（mm）",
)
for ax in (a, b):
    ax.axhline(0, color="#9d603d", ls="--", lw=1)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("参考站密度与 ZWD 预报   |   2019 开发集 · 双种子均值 · 正值表示误差降低")
fig.savefig(here / "density.png", dpi=155)
