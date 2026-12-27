"""Plot aggregate station RMSE and paired intervals. Requires a Chinese font."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/gpt3_field"
INK, SUB, AQUA, ORANGE, GRID = "#122e41", "#456277", "#00786e", "#ad521f", "#d9e3e9"


def plot(font):
    mpl.rcParams.update({"font.family": font, "text.color": INK, "axes.labelcolor": SUB,
                         "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.edgecolor": GRID, "font.size":11,
                         "xtick.color":SUB, "ytick.color":SUB, "pdf.fonttype":42})
    frame = pd.read_csv(HERE / "paired/means.csv", dtype={"model":str})
    krig = pd.read_csv(HERE / "kriging.csv").groupby("references").mean(numeric_only=True)
    ci = pd.read_csv(HERE / "paired/ci.csv").query("sampling == 'two_way'").set_index("endpoint")
    fig = plt.figure(figsize=(12.4, 6.25), facecolor="white")
    fig.text(.054, .91, "季节背景场对稀疏站网 ZWD 估计的影响", weight="bold", size=20)
    fig.text(.054, .851, "美国西部   /   2019 年开发集   /   180 次起报   /   211 个有效站代码   /   单位为 mm",
             color=SUB, size=11)
    fig.add_artist(Line2D([.054,.952],[.81,.81],transform=fig.transFigure,color=GRID,lw=1))
    fig.text(.054,.742,"A    当前时刻的站均 RMSE", weight="bold", size=13)
    fig.text(.537,.742,"B    182 个参考站下的图网络误差变化", weight="bold", size=13)
    a = fig.add_axes([.088,.248,.361,.389])
    a.set_axisbelow(True)
    a.grid(axis="y",color=GRID,lw=.7)
    x = np.arange(3)
    def series(model):
        return frame[frame.model == model].sort_values("density").now.to_numpy()
    for label, color, old, new in (
        ("图网络", AQUA, series("111"), series("gpt3")),
        ("克里金", ORANGE, krig.kriging_mm.to_numpy(), krig.gpt3_kriging_mm.to_numpy())):
        a.plot(x,old,"o-",color=color,markersize=8,lw=1.9,markerfacecolor="white",
               markeredgewidth=1.5,label=label)
        a.plot(x,new,"s--",color=color,markersize=3.7,lw=1.35,markeredgecolor="white",
               markeredgewidth=.4)
    a.set_xticks(x, [91,182,363])
    a.set_xlabel("计划参考站数", labelpad=7)
    a.set_yticks(np.arange(8,13))
    a.set(xlim=(-.15,2.15), ylim=(7.95,12.1))
    a.tick_params(length=0, pad=7)
    a.legend(loc="lower left", bbox_to_anchor=(-.055,1.005), ncol=2,
             frameon=False, handlelength=1.8, borderaxespad=0)
    fig.text(.30,.667,"○ 原方法   ■ 加 GPT3", color=SUB, size=9)
    b = fig.add_axes([.624,.248,.291,.389])
    b.axvline(0,color=INK,lw=1.1,zorder=1)
    b.axvline(-.10,color=SUB,lw=1,ls=(0,(3,3)),zorder=1)
    bounds = []
    for j, name in enumerate(["now","future","h6"]):
        row = ci.loc[name]
        lo, hi = (row.sim_lo,row.sim_hi) if j==0 else (row.lo,row.hi)
        bounds += [lo,hi]
        b.plot([lo,hi],[2-j]*2,color=AQUA,lw=2)
        b.plot([lo,hi],[2-j]*2,"|",color=AQUA,ms=8,markeredgewidth=1.35)
        b.plot(row.estimate,2-j,"o",color=AQUA,ms=7)
        b.text(row.estimate,2-j+.215,f"{row.estimate:+.3f}",color=AQUA,
               ha="center",size=11,weight="bold",
               bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    b.set_yticks([2,1,0],["当前","1–6 h 均值","第 6 h"])
    b.set(xlim=(min(-.12,min(bounds)-.018),max(.045,max(bounds)+.018)),ylim=(-.48,2.55))
    b.set_xlabel("加入 GPT3 后的变化（负值表示改善）", labelpad=7)
    b.tick_params(length=0, pad=7)
    fig.text(.537,.667,"横线为 95% 配对区间，虚线为当前时刻的改善门槛",color=SUB,size=10)
    fig.text(.054,.062,"每档含 3 套布局。图网络先分别评分，再对两次训练取平均。区间由 14 天与 200 km 空间块配对重抽样 4,096 次得到。",
             color=SUB,size=10)
    OUT.mkdir(exist_ok=True, parents=True)
    for ext in ("png","pdf"):
        fig.savefig(OUT / ("background_2019."+ext),dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--font",default="Microsoft YaHei")
    plot(p.parse_args().font)
