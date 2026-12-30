"""Render the observed decision reversal and the paired writer controls."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
NAVY, CYAN, AMBER, DIM = "#192F47", "#007E83", "#C75429", "#526477"
font = next(name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if name in {f.name for f in fm.fontManager.ttflist})
plt.rcParams.update({"font.family": font, "font.size": 12, "text.color": NAVY, "axes.labelcolor": DIM,
                     "xtick.color": DIM, "ytick.color": DIM, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#B8C7D3",
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.unicode_minus": False})


def save(fig, name):
    fig.savefig(HERE/"pilot"/(name+".png"), dpi=155, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def results():
    a = pd.read_csv(HERE/"pilot/precision_summary.csv")
    b = pd.read_csv(HERE/"pilot/paired_intervals.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.7, 4.8))
    fig.subplots_adjust(wspace=.53, bottom=.2, top=.76, left=.075, right=.97)
    for ax, title in zip((left, right), ("a    最优选择随保存位数改变", "b    分精度选站的误差变化")):
        ax.set_title(title, fontsize=16, color=NAVY, loc="left", pad=40, fontweight="bold")
        ax.set_axisbelow(True)
    left.grid(axis="y", color="#E3E9EF")
    left.set_ylim(-5, 105)
    left.set_xlim(-.18, 4.25)
    left.set_yticks([0, 24, 48, 72, 96])
    left.set_xticks(range(5), ["1 bit", "2 bits", "3 bits", "4 bits", "完整值"])
    left.set_ylabel("近侧更优的几何数（共 96 组）", labelpad=10)
    for law, marker, color, label in (("M", "o", CYAN, "平移混合场"), ("G", "s", AMBER, "同协方差高斯场")):
        y = a.loc[a.law == law, "near_wins"].to_numpy()
        left.plot(range(5), y, c=color, marker=marker, lw=2.5, markersize=7, label=label)
        for i in (1, 4):
            left.annotate(str(y[i]), (i, y[i]), xytext=((-18, 6) if i == 1 else (7, -14)),
                          color=color, textcoords="offset points", fontsize=12)
    left.legend(loc="lower left", bbox_to_anchor=(-.035, 1.01), ncol=2, frameon=False,
                fontsize=11, borderpad=0, columnspacing=1.4, handlelength=1.6)
    right.axvline(0, c="#9AAABD", lw=1.2)
    labels = ["混合场", "高斯场", "混合场", "高斯场"]
    right.set_yticks([3, 2, 1, 0], labels)
    right.set_ylim(-.55, 3.55)
    right.set_xlim(-2.45, 1.05)
    right.set_xticks([-2, -1, 0, 1])
    right.grid(axis="x", color="#E3E9EF")
    right.axhline(1.5, color="#C7D1DD", lw=1)
    for i, (key, marker, color, name) in enumerate([("transformer", "o", "#3257A0", "Transformer"),
                                                   ("graph", "s", "#894D94", "图网络")]):
        for j, comparison in enumerate(("M_all_pooled", "G_all_pooled", "M_all_rate_only",
                                        "G_all_rate_only")):
            row = b[(b.arch == key) & (b.contrast == comparison) & (b.metric == "delta_B")].iloc[0]
            right.errorbar(row.point, 3-j+.14-.28*i, xerr=[[row.point-row.low], [row.high-row.point]],
                           marker=marker, color=color, lw=2, capsize=3, markersize=6,
                           label=name if not j else None)
    for y, label in ((.745, "对比不区分\n位数的规则"), (.255, "对比只按\n位数选择")):
        right.text(-.23, y, label, ha="right", va="center", transform=right.transAxes,
                   fontsize=11.5, linespacing=1.4, color=NAVY)
    right.legend(loc="lower left", bbox_to_anchor=(-.035, 1.01), ncol=2, frameon=False,
                 fontsize=11, borderpad=0)
    right.set_xlabel("五档平均 MSE 差（模拟 mm²）    负值为改善", labelpad=11)
    left.set_xlabel("早期观测的保存精度", labelpad=11)
    save(fig, "results")


def structure():
    fig, ax = plt.subplots(figsize=(13.0, 4.05))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.05)
    ax.axis("off")
    for x, head, desc in ((.12, "①   选择", "提前一小时"), (4.55, "②   保存", "一个早期读数"),
                          (8.68, "③   读取", "同一预测时刻")):
        ax.text(x, 3.75, head, fontsize=16, fontweight="bold", va="center")
        ax.text(x+1.65, 3.75, desc, color=DIM, va="center")
    for x in (4.20, 8.37):
        ax.plot([x, x], [.12, 3.32], lw=1, c="#D5DEE7")

    def node(x, y, text, c=NAVY, bg="#EAF0F6"):
        ax.text(x, y, text, ha="center", va="center", fontsize=12, color=c, linespacing=1.45,
                bbox=dict(boxstyle="round,pad=.57", fc=bg, ec="none"))

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=DIM, lw=1.4, mutation_scale=12))

    node(2.07, 2.62, "候选站和预定后报站位置\n目标位置  ·  可用位数")
    arrow(2.07, 2.08, 2.07, 1.63)
    node(2.07, 1.10, "按精度拟合的线性评分器\n在两个早期站中选一个", CYAN, "#E0F2EF")
    arrow(3.73, 1.10, 4.91, 1.10)
    node(6.29, 2.62, "早期读数 A")
    arrow(6.29, 2.28, 6.29, 1.64)
    node(6.29, 1.10, "储存所选站的编号\n与量化读数或原值", CYAN, "#E0F2EF")
    arrow(7.64, 1.10, 9.00, 1.10)
    node(10.67, 2.62, "后报 B 到达或被屏蔽", AMBER, "#FBECE4")
    arrow(10.67, 2.28, 10.67, 1.64)
    node(10.67, 1.10, "冻结 Transformer 或图网络\n预测未布站位置的场值")
    save(fig, "structure")


def missing():
    df = pd.read_csv(HERE/"pilot/missing_intervals.csv")
    fig, ax = plt.subplots(figsize=(9, 3.55))
    fig.subplots_adjust(left=.22, top=.74, bottom=.24, right=.95)
    ax.set_title("同为 20% 上报率，缺测机制改变了校正效果", fontsize=15,
                 fontweight="bold", pad=39, loc="left", color=NAVY)
    ax.axvline(0, c="#7D8EA3", lw=1)
    ax.set_xlim(-4, 7)
    ax.set_ylim(-.6, 1.6)
    ax.set_xlabel("历史校正减直接估计的选站损失（模拟 mm²）", labelpad=10)
    ax.set_yticks([1, 0], ["随机上报", "只在强信号时上报"])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E9EF")
    for i, (law, marker, color, label) in enumerate([("M", "o", CYAN, "平移混合场"),
                                                  ("G", "s", AMBER, "同协方差高斯场")]):
        for j, mode in enumerate(("random", "tail")):
            row = df[(df.law == law) & (df.contrast == mode+"_centered")].iloc[0]
            y = 1-j+.168-i*.336
            ax.errorbar(row.point, y, xerr=[[row.point-row.low], [row.high-row.point]],
                        marker=marker, color=color, lw=2, capsize=3, markersize=7,
                        label=label if not j else None)
            ax.annotate(f"{row.point:+.2f}", (row.point, y), xytext=(0, 9 if not i else -17),
                        textcoords="offset points", ha="center", color=color, fontsize=11)
    ax.legend(loc="lower left", bbox_to_anchor=(-.015, 1.02), ncol=2, frameon=False,
              fontsize=11, borderpad=0)
    save(fig, "missing")


if __name__ == "__main__":
    results()
    structure()
    missing()
