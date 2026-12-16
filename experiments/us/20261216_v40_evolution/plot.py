from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

root = Path(__file__).parent
fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


scores = {
    r["arm"]: r
    for r in read("availability.csv")
    if r["subset"] == "all" and r["seed"] == "avg"
}
records = read("interventions.csv")
assert len(scores) == 11
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
for arm, label, color in [
    ("blind", "无本站历史", "#626c81"),
    ("latest", "仅最近一次", "#b77515"),
    ("direct", "多尺度历史", "#007873"),
    ("robust", "断测增强", "#993957"),
]:
    a.plot(
        range(7),
        [float(scores[arm][f"h{i}"]) for i in range(7)],
        "o-",
        label=label,
        color=color,
        ms=4,
    )
gaps = [0, 2, 5, 11, 23, 71, 168]
for arm, label, color in [
    ("direct", "多尺度历史", "#007873"),
    ("robust", "断测增强", "#993957"),
    ("robustphysics", "断测增强与物理约束", "#3168bd"),
]:
    values = []
    for h in gaps:
        v = [
            float(r["mean1_6"])
            for r in records
            if r["arm"] == arm
            and int(r["masked_hours"]) == h
            and r["seed"] in ("17", "42")
        ]
        assert len(v) == 2
        values.append(np.mean(v))
    print(arm, np.round(values, 4))
    b.plot(range(7), values, "o-", label=label, color=color, ms=4)
b.axhline(
    float(scores["blind"]["mean1_6"]), ls="--", color="#626c81", label="无本站历史"
)
b.set_xticks(range(7), gaps)
a.set(
    xlabel="预报时效（小时）",
    ylabel="站点宏平均 RMSE（mm）",
    title="本站历史对各时效的贡献",
)
b.set(
    xlabel="额外遮蔽的最近小时数（等距列示）",
    ylabel="未来 1–6 小时平均 RMSE（mm）",
    title="连续断测下的预报误差",
)
for ax in (a, b):
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle(
    "ZWD 演变预报   |   2019 开发集 · 20% 参考站布局 · 双种子均值", fontsize=14
)
fig.savefig(root / "forecast.png", dpi=155)
