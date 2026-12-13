"""Generate publication-grade Chinese figures for the Space current-field showcase."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent

if Path("C:/Windows/Fonts/msyh.ttc").exists():
    font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")

plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

PALETTE = {
    "space": "#0F766E",      # Deep teal
    "kriging_h": "#D97706",  # Amber-orange
    "xgb_zwd": "#2563EB",    # Royal blue
    "xgb_tp": "#7C3AED",     # Violet (meteo contrast)
    "idw_h": "#64748B",      # Cool slate
    "gpt3": "#94A3B8",       # Light gray
}


def draw_architecture():
    fig, ax = plt.subplots(figsize=(15.2, 6.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def card(x, y, w, h, fc, ec, title, title_color):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.4,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=1
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h - 1.5, title,
            ha="center", va="top", fontsize=11.2, fontweight="bold", color=title_color, zorder=3
        )

    def node(x, y, w, h, text, fc="white", ec="#94A3B8", lw=1.1, fs=9.3, tc="#0F172A", bold=False):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.7",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc, linespacing=1.32, zorder=3
        )

    def arrow(x1, y1, x2, y2, color="#475569", lw=1.4, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, zorder=4
        )
        ax.add_patch(arr)

    ax.text(
        50, 46.6,
        "自适应站点图模型（Space）前向重建原理示意",
        ha="center", va="top", fontsize=14.5, fontweight="bold", color="#0F172A"
    )
    ax.text(
        50, 44.1,
        "输入为可见站的 ZWD 观测序列、静态地理特征与时间信息",
        ha="center", va="top", fontsize=10.0, color="#475569"
    )

    # Stage 1: Temporal encoding
    card(1.2, 6.8, 28.8, 35.0, "#F8FAFC", "#CBD5E1", "1. 多尺度因果时序编码（按站独立）", "#1E293B")
    node(2.8, 33.0, 25.6, 5.2, "可见条件站因果序列与 8 维地理地形\n(ZWD、缺失掩码、观测年龄、日/年时钟、高程)")
    node(2.8, 24.8, 25.6, 6.0, "四窗口先裁剪再分箱（防长窗渗入短窗）\n6h (6×1h)、24h (24×1h)\n168h (48 单元)、720h (71 单元)", fs=8.8)
    node(2.8, 17.3, 25.6, 5.1, "共享 2 层 4 头因果 Transformer（d = 128）\n取各非空窗口末单元归一化隐状态 $z_i^{(L)}$")
    node(
        2.8, 8.6, 25.6, 6.2,
        "四窗口固定等权融合\n$h_i^{(0)} = \\frac{1}{|\\mathcal{W}_i|} \\sum_{L \\in \\mathcal{W}_i} z_i^{(L)}$（屏蔽空窗）",
        fc="#ECFDF5", ec="#0F766E", lw=1.4, tc="#065F46", bold=True
    )
    arrow(15.6, 33.0, 15.6, 31.05)
    arrow(15.6, 24.8, 15.6, 22.65)
    arrow(15.6, 17.3, 15.6, 15.05)

    # Stage 2: True station graph
    card(32.8, 6.8, 32.8, 35.0, "#F0FDFA", "#5EEAD4", "2. 真实站点图双支路消息传递（× 2 层）", "#0F766E")
    node(
        34.6, 33.0, 29.2, 5.2,
        "动态重构当前有效观测节点集 $S_{\\mathrm{act}}(t)$\n真实物理测站即图节点，按实际可用观测构建拓扑",
        fc="white", ec="#0F766E", lw=1.1
    )
    node(
        34.5, 19.6, 15.2, 10.6,
        "局地多尺度注意力\n（排除自环）\n最近 8 / 32 / 96 异站\n4 维几何边偏置\n$(\\Delta x,\\Delta y,\\Delta z,\\ln d)$\n粗到细门控聚合",
        fc="white", ec="#0D9488", lw=1.1, fs=8.7
    )
    node(
        51.1, 19.6, 12.8, 10.6,
        "区域共同趋势\n（剔除自身）\n其余有效站均值\n$\\bar{h}_{-i}$ 与站际偏差\n$h_i - \\bar{h}_{-i}$\n映射提取大尺度背景",
        fc="white", ec="#0D9488", lw=1.1, fs=8.7
    )
    node(
        34.6, 8.6, 29.2, 7.6,
        "双支路残差融合与层更新\n$h_i \\leftarrow h_i + B_{\\mathrm{adapt}}(i) + R(i)$，再经 LN + FFN\n输出各观测站的空间增强节点表征",
        fc="#CCFBF1", ec="#0F766E", lw=1.3, tc="#115E59", fs=9.0
    )
    arrow(49.2, 33.0, 42.1, 30.45, color="#0F766E")
    arrow(49.2, 33.0, 57.5, 30.45, color="#0F766E")
    arrow(42.1, 19.6, 45.8, 16.45, color="#0F766E")
    arrow(57.5, 19.6, 52.6, 16.45, color="#0F766E")

    # Stage 3: Continuous spatial query
    card(68.4, 6.8, 30.4, 35.0, "#EFF6FF", "#93C5FD", "3. 连续坐标单向查询与邻域门控", "#1D4ED8")
    node(
        70.0, 33.0, 27.2, 5.2,
        "任意查询坐标 $(x_q, y_q, z_q)$ 与目标时钟\n无需目标站历史或气象；查询间无边，子集无关"
    )
    node(
        70.0, 24.4, 27.2, 6.0,
        "跨尺度条件站图读取（边界同距全并入）\n并行计算 $B_8(q), B_{32}(q), B_{96}(q)$ 读出向量"
    )
    node(
        70.0, 15.2, 27.2, 6.8,
        "粗到细单调自适应门控\n$B_{\\mathrm{adapt}}(q) = B_{96} + g_{32}(B_{32}-B_{96}) + g_8(B_8-B_{32})$\n其中 $0 \\leq g_8 = g_{32}\\tilde{g}_8 \\leq g_{32} \\leq 1$",
        fc="#DBEAFE", ec="#2563EB", lw=1.3, tc="#1E3A8A", bold=True, fs=8.8
    )
    node(
        70.0, 8.6, 27.2, 4.6,
        "回归头（LN → 128 → 256 → SiLU → 1）\n输出当前天顶湿延迟 $\\hat{Z}_q(t)$（mm）",
        fc="#0F766E", ec="#0F766E", lw=1.2, tc="white", bold=True
    )
    arrow(83.6, 33.0, 83.6, 30.65, color="#1D4ED8")
    arrow(83.6, 24.4, 83.6, 22.25, color="#1D4ED8")
    arrow(83.6, 15.2, 83.6, 13.45, color="#1D4ED8")

    # Inter-stage connections
    arrow(28.65, 11.7, 34.35, 35.6, color="#0F766E", lw=1.6, rad=-0.16)
    arrow(64.05, 12.4, 69.75, 27.4, color="#1D4ED8", lw=1.6, rad=-0.12)

    # Bottom training banner
    node(
        1.2, 1.0, 97.6, 4.1,
        "训练约束与空间正则：2016–2018 年 908 站拟合 | 30% 概率屏蔽查询周围 100 km 内全部条件站（空间挖洞） | 目标函数含 150 km 内站对差值正则项（权重 0.25）",
        fc="#F1F5F9", ec="#CBD5E1", lw=1.0, fs=9.2, tc="#334155"
    )

    fig.savefig(FIG_DIR / "space_architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def draw_station_paired():
    st = pd.read_csv(ROOT / "station_rmse.csv")
    ci = pd.read_csv(ROOT / "spatial_ci.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1), dpi=300, constrained_layout=True)

    # Panel A & B: Paired scatter plots
    panels = [
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], "(a) 211 站配对：Space 与 Kriging-H", 169),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], "(b) 211 站配对：Space 与 XGBoost-ZWD", 201),
    ]
    lim_max = 32.5
    for ax, (col, label, color, title, wins) in zip(axes[:2], panels):
        win_mask = st["space"] < st[col]
        ax.fill_between([2, lim_max], [2, 2], [2, lim_max], color="#F0FDFA", alpha=0.85, zorder=0)
        ax.plot([2, lim_max], [2, lim_max], ls="--", lw=1.2, color="#64748B", zorder=1, label="1:1 等误差线")
        ax.scatter(
            st.loc[win_mask, col], st.loc[win_mask, "space"],
            s=28, color=PALETTE["space"], alpha=0.82, edgecolors="white", linewidth=0.35,
            zorder=3, label=f"Space 更低（{wins} / 211 站）"
        )
        ax.scatter(
            st.loc[~win_mask, col], st.loc[~win_mask, "space"],
            s=30, color=color, alpha=0.88, marker="^", edgecolors="white", linewidth=0.35,
            zorder=4, label=f"{label} 更低（{211 - wins} / 211 站）"
        )

        # Callout key stations cleanly
        if col == "kriging_h":
            notes = [
                ("P490", (-42, -16)),
                ("P652", (-40, -18)),
                ("PMOB", (-4, 34)),
                ("GUAX", (-46, -4)),
                ("TNPP", (-46, 12)),
            ]
        else:
            notes = [
                ("P652", (-36, -18)),
                ("P490", (-38, 16)),
                ("WHBR", (-46, 12)),
                ("GUAX", (-44, -6)),
            ]
        for code, offset in notes:
            row = st[st["station"] == code].iloc[0]
            ax.annotate(
                f"{code}\n({row[col]:.1f}→{row['space']:.1f})",
                xy=(row[col], row["space"]), xytext=offset, textcoords="offset points",
                fontsize=7.8, color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8, shrinkA=0, shrinkB=3),
                ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", alpha=0.92, lw=0.6)
            )

        ax.set_xlim(2.5, lim_max)
        ax.set_ylim(2.5, lim_max)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{label} 单站 RMSE (mm)", fontsize=10)
        ax.set_ylabel("Space 单站 RMSE (mm)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.grid(alpha=0.22, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#E2E8F0")

    # Panel C: Paired station gains & 95% CIs
    ax = axes[2]
    refs = [
        ("xgb_tp", "XGBoost-TP\n(另用温压)", PALETTE["xgb_tp"]),
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"]),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"]),
    ]
    rng = np.random.default_rng(2026)
    ax.axvline(0, color="#475569", lw=1.1, ls="--", zorder=1)
    y_pos = np.arange(len(refs))

    for idx, (col, label, color) in enumerate(refs):
        gains = (st[col] - st["space"]).to_numpy()
        jitter = rng.uniform(-0.18, 0.18, size=len(gains))
        ax.scatter(
            gains, np.full_like(gains, idx) + jitter,
            s=14, color=color, alpha=0.28, edgecolors="none", zorder=2
        )
        row = ci[ci["reference"] == col].iloc[0]
        mean_g = -row["delta"]
        t_lo, t_hi = -row["time_hi"], -row["time_lo"]
        s_lo, s_hi = -row["space_hi"], -row["space_lo"]
        # Plot spatial CI (wider outer bar) and temporal CI (inner thick bar)
        ax.plot([s_lo, s_hi], [idx + 0.14, idx + 0.14], color="#0F172A", lw=2.0, zorder=4,
                label="100 km 空间网格 95% 区间" if idx == 0 else None)
        ax.plot([t_lo, t_hi], [idx - 0.14, idx - 0.14], color=PALETTE["space"], lw=3.0, zorder=4,
                label="7 日时间块 95% 区间" if idx == 0 else None)
        ax.scatter([mean_g], [idx], s=55, color="#0F172A", zorder=5)
        ax.text(
            mean_g + 0.3, idx + 0.30,
            f"均值 +{mean_g:.2f} mm ({int(row['wins'])}/211 站胜出)",
            fontsize=8.3, fontweight="bold", color="#0F172A", va="bottom", ha="left"
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[1] for r in refs], fontsize=9.5)
    ax.set_ylim(-0.55, len(refs) - 0.25)
    ax.set_xlim(-3.2, 23.5)
    ax.set_xlabel("单站误差降幅：对照 RMSE − Space RMSE (mm)", fontsize=10)
    ax.set_title("(c) 逐站降幅分布与配对 95% 区间", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="x", alpha=0.22, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.9, edgecolor="#E2E8F0")

    fig.suptitle(
        "2019 年开发集（20% 条件站布局）211 个目标站逐站重建误差对比",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(FIG_DIR / "station_paired_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def draw_pair_and_season():
    df = pd.read_csv(ROOT / "spatial.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300, constrained_layout=True)

    # Panel A: pair_km at 20%
    ax = axes[0]
    p20 = df[(df["density_pct"] == 20) & (df["stratum"] == "pair_km")]
    order_p = ["0:10", "10:25", "25:50", "50:100"]
    labels_p = ["(0, 10]\n53 对", "(10, 25]\n242 对", "(25, 50]\n565 对", "(50, 100]\n1,072 对"]
    models_p = [
        ("gpt3", "GPT3 经验格网", PALETTE["gpt3"], "--", "s"),
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], "-", "o"),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], "-", "^"),
        ("idw_h", "IDW-H", PALETTE["idw_h"], ":", "d"),
        ("space", "Space (自适应站点图)", PALETTE["space"], "-", "o"),
    ]
    x = np.arange(len(order_p))
    for m, lbl, col, ls, mk in models_p:
        sub = p20[p20["model"] == m].set_index("range").loc[order_p]
        lw = 2.6 if m == "space" else 1.6
        ms = 6.5 if m == "space" else 5.0
        ax.plot(x, sub["macro_rmse"], color=col, ls=ls, marker=mk, lw=lw, ms=ms, label=lbl, zorder=4 if m == "space" else 2)
    # Annotate (0,10] km key values
    s_010 = p20[(p20["model"] == "space") & (p20["range"] == "0:10")]["macro_rmse"].iloc[0]
    k_010 = p20[(p20["model"] == "kriging_h") & (p20["range"] == "0:10")]["macro_rmse"].iloc[0]
    x_010 = p20[(p20["model"] == "xgb_zwd") & (p20["range"] == "0:10")]["macro_rmse"].iloc[0]
    ax.annotate(
        f"Space: {s_010:.3f} mm\n(Kriging {k_010:.3f} / XGB {x_010:.3f})",
        xy=(0, s_010), xytext=(0.45, 4.35),
        fontsize=8.2, fontweight="bold", color=PALETTE["space"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["space"], lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=PALETTE["space"], lw=0.8)
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_p, fontsize=9.0)
    ax.set_ylim(3.5, 17.2)
    ax.set_ylabel("站对当前场差值 RMSE (mm)", fontsize=10)
    ax.set_xlabel("两目标站水平距离区间（km，左开右闭）", fontsize=9.5)
    ax.set_title("(a) 近站相对差值空间一致性（确定性点差）", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Season at 20%
    ax = axes[1]
    s20 = df[(df["density_pct"] == 20) & (df["stratum"] == "season")]
    order_s = ["DJF", "MAM", "JJA", "SON"]
    labels_s = ["冬季 (DJF)", "春季 (MAM)", "夏季 (JJA)", "秋季 (SON)"]
    x = np.arange(len(order_s))
    w = 0.25
    bars_cfg = [
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], -w),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], 0.0),
        ("space", "Space", PALETTE["space"], w),
    ]
    for m, lbl, col, offset in bars_cfg:
        sub = s20[s20["model"] == m].set_index("range").loc[order_s]
        bars = ax.bar(x + offset, sub["macro_rmse"], width=w * 0.92, color=col, alpha=0.92 if m == "space" else 0.80, label=lbl)
        if m == "space":
            for b, v in zip(bars, sub["macro_rmse"]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["space"])
    jja_row = s20[(s20["model"] == "space") & (s20["range"] == "JJA")].iloc[0]
    ax.annotate(
        f"夏季偏差 {jja_row['bias']:.2f} mm\n|误差| P95 = {jja_row['p95_abs']:.1f} mm",
        xy=(2 + w, jja_row["macro_rmse"] + 0.85), xytext=(2.05, 16.5),
        fontsize=8.1, color="#0F172A", ha="center",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#D97706", lw=0.8)
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_s, fontsize=9.2)
    ax.set_ylim(0, 18.8)
    ax.set_ylabel("站宏 RMSE (mm)", fontsize=10)
    ax.set_xlabel("评价起报季节", fontsize=9.5)
    ax.set_title("(b) 四季重建误差与夏季系统性低估", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel C: 10% / 20% / 40% Density scaling
    ax = axes[2]
    all_df = df[df["stratum"] == "all"]
    dens = [10, 20, 40]
    x = np.arange(len(dens))
    models_d = [
        ("idw_h", "IDW-H", PALETTE["idw_h"], ":", "d"),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], "-", "^"),
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], "-", "o"),
        ("xgb_tp", "XGBoost-TP (另用温压)", PALETTE["xgb_tp"], "--", "s"),
        ("space", "Space (纯 GNSS)", PALETTE["space"], "-", "o"),
    ]
    for m, lbl, col, ls, mk in models_d:
        sub = all_df[all_df["model"] == m].set_index("density_pct").loc[dens]
        lw = 2.6 if m == "space" else 1.6
        ms = 6.5 if m == "space" else 5.0
        ax.plot(x, sub["macro_rmse"], color=col, ls=ls, marker=mk, lw=lw, ms=ms, label=lbl, zorder=4 if m == "space" else 2)
        if m == "space":
            for xi, v in zip(x, sub["macro_rmse"]):
                ax.text(xi, v - 0.42, f"{v:.3f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color=PALETTE["space"])

    ax.axhline(10.8332, color=PALETTE["xgb_zwd"], ls=":", lw=1.0, alpha=0.65)
    ax.text(0.05, 14.3, "10% 密度 Space (10.900)\n低于 20% 密度 Kriging-H (11.600)",
            fontsize=8.0, color=PALETTE["space"],
            bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=PALETTE["space"], lw=0.75))
    ax.set_xticks(x)
    ax.set_xticklabels(["10% 极稀疏\n(~91 站)", "20% 主布局\n(~182 站)", "40% 较稠密\n(~363 站)"], fontsize=9.0)
    ax.set_ylim(7.8, 15.2)
    ax.set_ylabel("全区 211 站宏 RMSE (mm)", fontsize=10)
    ax.set_xlabel("条件观测站网比例（以 908 训练站为分母）", fontsize=9.5)
    ax.set_title("(c) 三种站网密度下的精度缩放曲线", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "Space 当前场重建的空间一致性、季节特性与站网密度敏感性（2019 年开发集）",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(FIG_DIR / "pair_and_season_analysis.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def draw_geography_bounds():
    df = pd.read_csv(ROOT / "spatial.csv")
    sub20 = df[df["density_pct"] == 20]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=300, constrained_layout=True)

    # Panel A: distance_km
    ax = axes[0]
    d_order = ["-inf:25", "25:50", "50:100", "100:200", "200:inf"]
    d_labels = ["<25\n(50站)", "25–50\n(130站)", "50–100\n(164站)", "100–200\n(81站)", "≥200\n(20站)"]
    x = np.arange(len(d_order))
    for m, lbl, col, ls, mk in [
        ("idw_h", "IDW-H", PALETTE["idw_h"], ":", "d"),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], "-", "^"),
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], "-", "o"),
        ("space", "Space", PALETTE["space"], "-", "o"),
    ]:
        part = sub20[(sub20["stratum"] == "distance_km") & (sub20["model"] == m)].set_index("range").loc[d_order]
        ax.plot(x, part["macro_rmse"], color=col, ls=ls, marker=mk, lw=2.5 if m == "space" else 1.6, ms=6.0 if m == "space" else 4.8, label=lbl, zorder=4 if m == "space" else 2)
    ax.axvspan(3.55, 4.45, color="#FEF3C7", alpha=0.55, zorder=0)
    ax.annotate(
        "≥200 km（仅 20 站）\nKriging-H 22.26 < Space 24.69",
        xy=(4, 22.257), xytext=(1.95, 19.0),
        fontsize=8.1, fontweight="bold", color="#92400E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec="#D97706", lw=0.8)
    )
    ax.set_xticks(x)
    ax.set_xticklabels(d_labels, fontsize=8.8)
    ax.set_ylim(5, 34.5)
    ax.set_ylabel("站宏 RMSE (mm)", fontsize=10)
    ax.set_xlabel("最近当时有效观测站水平距离（km，左闭右开）", fontsize=9.3)
    ax.set_title("(a) 水平距离分层与远距外推边界", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: height_gap_m
    ax = axes[1]
    h_order = ["-inf:300", "300:500", "500:1000", "1000:inf"]
    h_labels = ["<300\n(165站)", "300–500\n(112站)", "500–1,000\n(131站)", "≥1,000\n(98站)"]
    x = np.arange(len(h_order))
    for m, lbl, col, ls, mk in [
        ("idw_h", "IDW-H", PALETTE["idw_h"], ":", "d"),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], "-", "^"),
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], "-", "o"),
        ("space", "Space", PALETTE["space"], "-", "o"),
    ]:
        part = sub20[(sub20["stratum"] == "height_gap_m") & (sub20["model"] == m)].set_index("range").loc[h_order]
        ax.plot(x, part["macro_rmse"], color=col, ls=ls, marker=mk, lw=2.5 if m == "space" else 1.6, ms=6.0 if m == "space" else 4.8, label=lbl, zorder=4 if m == "space" else 2)
    ax.annotate(
        "", xy=(3, 10.607), xytext=(3, 14.722),
        arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=1.4)
    )
    ax.text(
        2.88, 12.66, "−4.115 mm\n(降幅 27.9%)",
        ha="right", va="center", fontsize=8.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec="#0F766E", lw=0.75)
    )
    ax.set_xticks(x)
    ax.set_xticklabels(h_labels, fontsize=8.8)
    ax.set_ylim(8.5, 16.5)
    ax.set_ylabel("站宏 RMSE (mm)", fontsize=10)
    ax.set_xlabel("与最近当时有效站绝对高差（m，左闭右开）", fontsize=9.3)
    ax.set_title("(b) 按最近站绝对高差分组的误差", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel C: Altitude and Coast distance combined grouped bars
    ax = axes[2]
    cats = [
        ("altitude_m", "-inf:500", "低海拔\n<500m"),
        ("altitude_m", "500:1500", "中海拔\n0.5–1.5km"),
        ("altitude_m", "1500:inf", "高海拔\n≥1.5km"),
        ("coast_km", "-inf:50", "近海\n<50km"),
        ("coast_km", "50:200", "过渡\n50–200km"),
        ("coast_km", "200:inf", "内陆\n≥200km"),
    ]
    x = np.arange(len(cats))
    w = 0.26
    for m, lbl, col, offset in [
        ("kriging_h", "Kriging-H", PALETTE["kriging_h"], -w),
        ("xgb_zwd", "XGBoost-ZWD", PALETTE["xgb_zwd"], 0.0),
        ("space", "Space", PALETTE["space"], w),
    ]:
        vals = [
            sub20[(sub20["stratum"] == st_name) & (sub20["range"] == rg) & (sub20["model"] == m)]["macro_rmse"].iloc[0]
            for st_name, rg, _ in cats
        ]
        bars = ax.bar(x + offset, vals, width=w * 0.9, color=col, alpha=0.92 if m == "space" else 0.78, label=lbl)
        if m == "space":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["space"])

    ax.axvline(2.5, color="#CBD5E1", lw=1.2, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cats], fontsize=8.3)
    ax.set_ylim(0, 15.8)
    ax.set_ylabel("站宏 RMSE (mm)", fontsize=10)
    ax.set_xlabel("地形海拔分组（左）与海岸距离分组（右）", fontsize=9.3)
    ax.set_title("(c) 海拔与海陆过渡带稳定性对照", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncol=3, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle(
        "地形复杂性、海陆分布与稀疏外推距离下的性能边界（2019 年开发集 · 20% 布局）",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(FIG_DIR / "geography_and_bounds.png", dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    draw_architecture()
    draw_station_paired()
    draw_pair_and_season()
    draw_geography_bounds()
    print("Generated 4 figures in", FIG_DIR)
