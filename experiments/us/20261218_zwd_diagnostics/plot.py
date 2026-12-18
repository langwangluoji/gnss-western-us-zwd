from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

here = Path(__file__).parent


def read(f):
    return pd.read_csv(here / (f + ".csv"))


plt.rcParams["font.family"] = FontProperties(
    fname="C:/Windows/Fonts/msyh.ttc"
).get_name()
plt.rcParams["axes.unicode_minus"] = False
navy, red, green, gold = "#23466a", "#b44228", "#007f77", "#cc8723"
fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
a, b, c, d = axes.flatten()
t = read("temporal").groupby(["field", "lag"]).mean(numeric_only=True)
for name, color, label in [("obs", navy, "本站 ZWD"), ("e0", red, "当前重建误差")]:
    y = t.loc[name].loc[:48, "corr"]
    a.plot(y.index, y, "o-", color=color, label=label, ms=4)
a.set_xticks([1, 6, 12, 24, 36, 48])
a.set_xlabel("相隔时间（小时）")
a.set_title("A   重建误差的时间相关性衰减更快")
s = read("spatial").groupby(["field", "lo"]).mean(numeric_only=True)
for name, color, label in [
    ("obs", navy, "ZWD"),
    ("e0", red, "当前误差"),
    ("e6", green, "第 6 小时误差"),
]:
    y = s.loc[name].iloc[:7]
    b.plot((y.index + y.hi) / 2, y["corr"], "o-", color=color, label=label, ms=4)
b.set_title("B   第 6 小时误差在更大范围内相关")
b.set_xlabel("站间距离（km，按区间中点绘制）")
for ax in (a, b):
    ax.set_ylabel("平均相关系数")
    ax.set_ylim(-0.06, 1.05)
    ax.axhline(0, c="#a1a1a1", lw=0.8)
    ax.legend(frameon=False, fontsize=9)
o = read("observed_only").groupby("arm").mean(numeric_only=True)
for name, color, label in [
    ("matched", navy, "v4.8 无本站值"),
    ("lag_error", red, "上小时实测残差改正"),
    ("v45", green, "v4.5 真实历史"),
]:
    c.plot(
        range(7),
        o.loc[name, [f"h{i}" for i in range(7)]],
        "o-",
        ms=4,
        color=color,
        label=label,
    )
c.set_title("C   本站有上小时实测的共同样本")
c.set_xlabel("预报时效（小时）")
c.set_ylabel("站宏 RMSE（mm）")
c.legend(frameon=False, fontsize=9)
r = read("density")
r = r[r.group == "all"].groupby("pct").mean(numeric_only=True)
for name, color, label in [
    ("h0", red, "当前"),
    ("mean1_6", navy, "未来 1–6 h"),
    ("h6", green, "第 6 小时"),
]:
    d.plot(r.index, r[name], "o-", color=color, label=label, ms=4)
d.set_xticks(r.index)
d.set_title("D   参考站加密对当前重建帮助更大")
d.set_xlabel("参考站比例（%）")
d.set_ylabel("站宏 RMSE（mm）")
d.legend(frameon=False, fontsize=9)
for ax in axes.flat:
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
fig.suptitle("美国西部 ZWD 场与 v4.8 残差  |  2019 开发集", fontsize=16)
fig.tight_layout(pad=1.55)
fig.savefig(here / "diagnostics.png", dpi=110)
