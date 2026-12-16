from pathlib import Path
import pandas as pd
import numpy as np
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
d = pd.read_csv(here / "pairs.csv")
d = d[(d.ref == "baseline") & (d.score == "mean1_6")].sort_values("difference")
labels = dict(
    adaptive="自适应 Transformer",
    fixed="固定 168 h Transformer",
    wide="固定 336 h Transformer",
    inverted="站点间注意力",
    shared="共享 CNN + LSTM",
    mixer="多尺度分解",
    hybrid="地形混合",
    ssm="选择性状态空间",
    period="周期折叠",
    lagadaptive="自适应 + 时滞图",
    tcn="膨胀 TCN",
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(12, 5.4), layout="constrained", width_ratios=[1.25, 1]
)
y = np.arange(len(d))
a.hlines(y, -d.hi, -d.lo, color="#7d96ae", lw=2)
a.scatter(
    -d.difference,
    y,
    c=["#067969" if k == "adaptive" else "#365e98" for k in d.model],
    s=34,
)
a.axvline(0, color="#be603d", ls="--")
a.set(
    yticks=y,
    yticklabels=[labels[k] for k in d.model],
    title="五档等权平均 · 相对 v4.3 的改善",
    xlabel="未来 1–6 h 平均 RMSE 降低量（mm）及 95% 时间块区间",
)
a.invert_yaxis()
w = (
    pd.read_csv(here / "weights.csv")
    .groupby("role")[["w24", "w72", "w168", "w336"]]
    .mean()
    * 100
)
for j, (role, name, color) in enumerate(
    [("reference", "参考站", "#365e98"), ("target", "预测站", "#067969")]
):
    bars = b.bar(
        np.arange(4) + 0.36 * (j - 0.5), w.loc[role], 0.34, color=color, label=name
    )
    b.bar_label(bars, fmt="%.1f", padding=3)
b.set(
    xticks=np.arange(4),
    xticklabels=["24", "72", "168", "336"],
    ylim=(0, 46),
    title="20% 布局 · 自适应 Transformer",
    xlabel="嵌套历史窗口上限（小时）",
    ylabel="平均窗口权重（%）",
)
b.legend(frameon=False, ncol=2, loc="upper center")
fig.suptitle("ZWD 时间编码器开发评价   |   2019 · 允许本站历史 · 双种子", fontsize=15)
fig.savefig(here / "history.png", dpi=160)
