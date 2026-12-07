# -*- coding: utf-8 -*-
"""Generate the conceptual research map used by README and docs/research."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent
BLUE = "#DCE9F7"
BLUE_EDGE = "#6C8EBF"
GREEN = "#E2F0D9"
GREEN_EDGE = "#6A9E5B"
AMBER = "#FBE5D6"
AMBER_EDGE = "#C98352"
PURPLE = "#E8E0F3"
PURPLE_EDGE = "#8064A2"
GREY = "#F2F2F2"
INK = "#1F2937"
MUTED = "#4B5563"


def box(ax, x, y, w, h, fc, ec, title=None, body=None, title_size=12, body_size=10.5, lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    if title:
        ax.text(x + 0.018, y + h - 0.028, title, ha="left", va="top",
                fontsize=title_size, color=INK, fontweight="bold", zorder=3)
    if body:
        ax.text(x + 0.018, y + h - 0.075, body, ha="left", va="top",
                fontsize=body_size, color=MUTED, linespacing=1.55, zorder=3)


def arrow(ax, x1, y1, x2, y2, color="#6B7280", lw=1.8, style="-|>", rad=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                        linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1)
    ax.add_patch(a)


fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.text(0.04, 0.955, "稀疏 GNSS 天顶湿延迟场重建：研究框架", fontsize=23, color=INK, fontweight="bold", ha="left", va="top")
ax.text(0.04, 0.905, "把“均值场”和“不确定性”分开建模，再按任务分别评价；当前场、0–6 h 预报、概率场、区域验证不合并成单一排行榜。",
        fontsize=12.5, color=MUTED, ha="left", va="top")

# Data
box(ax, 0.04, 0.695, 0.64, 0.17, GREY, "#9CA3AF", "① 数据与任务",
    "美国西部 25–50°N、125–110°W，2016–2020；欧洲 273 训练站 + 63 确认站，2020–2024。\n"
    "输入：可见站 ZWD、温度、气压、缺测、地形与海岸；目标站标签不进入条件。\n"
    "任务：当前场重建 R｜0–6 h 预报 F｜概率场 P｜外部验证 X。", body_size=9.8)

# Mean field
box(ax, 0.04, 0.335, 0.64, 0.32, BLUE, BLUE_EDGE, "② 均值场：从背景到可查询点值",
    None, title_size=13)
sub = [
    (0.055, "背景场", "地形/海岸/高程\nU-Net 图 + GRU 历史"),
    (0.205, "历史创新校正", "可见站背景误差\n0/1/3 h · 50/150/300 km"),
    (0.355, "有向时序预报", "逐站因果 Transformer\n0–6 h · 四尺度注意力"),
    (0.505, "物理融合", "VMF3 湿延迟\n欧洲独立验证"),
]
for x, t, b in sub:
    box(ax, x, 0.39, 0.135, 0.215, "white", BLUE_EDGE, t, b, title_size=10.2, body_size=9.0, lw=1.0)
for x in [0.19, 0.34, 0.49]:
    arrow(ax, x, 0.497, x + 0.015, 0.497, color=BLUE_EDGE, lw=1.3)
ax.text(0.055, 0.350, "输出：任意坐标的 μ(t,h)，单位 mm；h=0 为当前场，h=1…6 为预报。",
        fontsize=9.2, color=MUTED, ha="left", va="bottom")

# Probability
box(ax, 0.04, 0.045, 0.64, 0.265, PURPLE, PURPLE_EDGE, "③ 不确定性：在冻结均值上生成条件残差场",
    None, title_size=13)
psub = [
    (0.055, "标准化残差", "e=(y−μ−b)/s\n2016–2019 训练统计"),
    (0.205, "Gaussian / GP", "条件均值与尺度\n天气相关的空间相关"),
    (0.355, "Affine 传输", "速度场输运\n同起点、同噪声对照"),
    (0.505, "Local 扩散", "非线性轨迹传输\n不改变确定性点值"),
]
for x, t, b in psub:
    box(ax, x, 0.10, 0.135, 0.175, "white", PURPLE_EDGE, t, b, title_size=10.2, body_size=9.0, lw=1.0)
for x in [0.19, 0.34, 0.49]:
    arrow(ax, x, 0.187, x + 0.015, 0.187, color=PURPLE_EDGE, lw=1.3)
ax.text(0.055, 0.060, "输出：点值 μ 与概率成员 Z；概率分支不替换均值场，点场与概率场分别报告。",
        fontsize=9.0, color=MUTED, ha="left", va="bottom")

# Evaluation column
box(ax, 0.715, 0.045, 0.245, 0.82, GREEN, GREEN_EDGE, "④ 分任务评价", None, title_size=13)
eval_lines = [
    ("点场", "站宏 RMSE（美国）\nmicro RMSE + 站宏（欧洲）\nMAE / Bias / P95"),
    ("概率场", "fair CRPS\nEnergy Score\n80% 覆盖率"),
    ("事件与增量", "20 mm 增湿/减湿 Brier\n小时增量 CRPS / RMSE"),
    ("统计", "同键配对 bootstrap\n以月份为重采样单元\n报告 95% 区间"),
]
yy = 0.785
for head, body in eval_lines:
    ax.text(0.735, yy, head, fontsize=10.8, color=INK, fontweight="bold", ha="left", va="top")
    ax.text(0.735, yy - 0.032, body, fontsize=9.2, color=MUTED, ha="left", va="top", linespacing=1.45)
    yy -= 0.165

ax.text(0.735, 0.105, "跨表不比较：美国站宏与欧洲 micro、\nRMSE 与 CRPS 不是同一评价对象。",
        fontsize=9.4, color="#7A4E00", ha="left", va="bottom")

# arrows to evaluation
arrow(ax, 0.68, 0.78, 0.715, 0.78, color=GREEN_EDGE, lw=1.5)
arrow(ax, 0.68, 0.50, 0.715, 0.50, color=GREEN_EDGE, lw=1.5)
arrow(ax, 0.68, 0.19, 0.715, 0.19, color=GREEN_EDGE, lw=1.5)

# between layers
arrow(ax, 0.36, 0.695, 0.36, 0.655, color="#6B7280", lw=1.8)
arrow(ax, 0.36, 0.335, 0.36, 0.310, color="#6B7280", lw=1.8)

ax.text(0.04, 0.022, "2026-12 重构版｜数字、口径与证据边界见 docs/research/06_RESULTS.md 与 07_EVIDENCE_AND_LIMITS.md",
        fontsize=9.5, color="#6B7280", ha="left", va="bottom")

fig.savefig(OUT / "overview.png", dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "overview.svg", bbox_inches="tight", facecolor="white")
print(OUT / "overview.png")
