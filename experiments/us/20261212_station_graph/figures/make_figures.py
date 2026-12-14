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
    """Space mean path at lead zero. All shapes omit the batch dimension."""
    from matplotlib.patches import Circle
    fig = plt.figure(figsize=(10, 13.2))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1000), ylim=(1320, 0))
    ax.axis("off")
    ink, muted, line = "#102A43", "#465C72", "#56718A"
    blue, teal, gold = "#2357B4", "#08776F", "#AB5214"
    sky, mint, sand = "#EAF2FF", "#E3F6F1", "#FFF2E2"

    def label(x, y, s, size=14, color=ink, bold=False, align="center"):
        ax.text(x, y, s, fontsize=size, ha=align, va="center", color=color,
                weight="bold" if bold else "normal", zorder=6)

    def box(x, y, w, h, fill, edge="none", radius=10):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    facecolor=fill, edgecolor=edge, lw=1.15, zorder=2))

    def link(points, color=line, tip=True):
        x,y = zip(*points)
        ax.plot(x,y,lw=1.55,color=color,zorder=3,solid_capstyle="round")
        if tip:
            ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle="-|>",
                         color=color,lw=1.6,mutation_scale=13,shrinkA=0,shrinkB=0,zorder=4))

    def down(x, a, b, color=line):
        link([(x,a),(x,b)], color)

    def section(y, num, title, color, note):
        box(28,y,944,42,color,radius=7)
        label(46,y+21,num+"    "+title,15,"white",True,"left")
        label(954,y+21,note,13,"white",False,"right")

    label(30,36,"Space   /   稀疏 GNSS 站网的湿延迟场重建",22,ink,True,"left")
    label(30,76,"当前时刻  h = 0      ·      S 个参考站      ·      Q 个目标位置      ·      图中省略批次维",13,muted,False,"left")
    section(106,"01","逐站时间编码",blue,"各站共享参数，独立提取历史特征")
    box(40,166,536,75,sky)
    label(308,187,"参考站 ZWD 序列  ·  S × 720 小时",15,blue,True)
    label(308,218,"观测值、缺测标记与时间信息",13)
    box(612,166,348,75,sky)
    label(786,187,"站点地理特征  ·  S × 8",15,blue,True)
    label(786,218,"位置、高程、海岸距离等",13)
    link([(308,241),(308,256)],blue,False)
    link([(104,256),(512,256)],blue,False)
    for x,t,n in zip([104,240,376,512],["6 小时","24 小时","7 天","30 天"],[6,24,48,71]):
        down(x,256,272,blue)
        box(x-63,272,126,68,"white","#91B2EA",7)
        label(x,292,t,14,blue,True)
        label(x,320,f"{n} 个单元",12,muted)
        down(x,340,365,blue)
    down(786,241,272,blue)
    box(612,272,348,68,"white","#91B2EA")
    label(786,293,"地理特征映射",14,blue,True)
    label(786,320,"8 → 128 → 128",13)
    down(786,340,365,blue)
    box(40,365,920,80,sky)
    label(500,387,"各窗口序列投影  +  地理嵌入    →    因果 Transformer × 2",16,blue,True)
    label(500,420,"4 头自注意力   ·   隐层 128 维   ·   每个窗口取最后一个时间单元的状态",13)
    down(500,445,467)
    box(155,467,690,48,"white","#91B2EA")
    label(500,491,"有效窗口等权融合    →    站点初始表示   S × 128",15,blue,True)

    section(540,"02","站点图消息传递  × 2",teal,"每层输入与输出均为 S × 128")
    down(500,515,538)
    down(500,582,600,teal)
    link([(255,600),(745,600)],teal,False)
    for x in (255,745):
        down(x,600,618,teal)
    for x in (40,530):
        box(x,618,430,122,mint)
    label(310,645,"局地多尺度注意力",15,teal,True)
    label(310,679,"最近 8 / 32 / 96 站",14)
    label(310,711,"按位置与高差融合邻站特征",12,muted)
    label(798,645,"区域共同趋势",15,teal,True)
    label(798,679,"其余有效站的均值",14)
    label(798,711,"结合本站与区域均值的差异",12,muted)
    pts=[(-36,-31),(10,-38),(37,-17),(-42,10),(28,33),(-12,36),(0,0)]
    for cx in [104,594]:
        for i,(u,v) in enumerate(pts):
            if i<6 and (cx==594 or i in [1,2,3,5]):
                link([(cx+u,679+v),(cx,679)],"#69ADA5",False)
            ax.add_patch(Circle((cx+u,679+v),8 if i==6 else 5.5,
                         fc=teal if i==6 else "white",ec=teal,lw=1.5,zorder=5))
    for x in (255,745):
        down(x,740,767,teal)
    link([(500,600),(500,767)],teal)
    box(145,767,710,50,"white","#65B6A7")
    label(500,792,"输入 + 局地消息 + 区域消息    →    残差前馈网络",15,teal,True)
    down(500,817,838)
    section(840,"03","连续坐标查询与解码",gold,"目标位置之间独立查询")
    box(40,902,430,83,mint)
    label(255,926,"更新后的参考站表示",15,teal,True)
    label(255,960,"S × 128    →    键 K、值 V",14)
    box(530,902,430,83,sand)
    label(745,926,"目标位置  Q × 8  +  时间编码",15,gold,True)
    label(745,960,"地理、时效与时钟嵌入   →   查询向量",13)
    link([(500,882),(500,892),(255,892),(255,902)],teal)
    for x,c in [(255,teal),(745,gold)]:
        down(x,985,1015,c)
    box(70,1015,860,85,sand)
    label(500,1040,"4 头交叉注意力    →    8 / 32 / 96 站邻域自适应融合",15,gold,True)
    label(500,1075,"每个目标位置从参考站中读取信息，得到空间特征  Q × 128",13)
    down(500,1100,1122,gold)
    link([(960,944),(979,944),(979,1148),(887,1148)],gold)
    box(113,1122,774,52,"white","#E6A56B")
    label(500,1148,"空间特征 + 查询向量    →    层归一化    →    128 → 256    →    SiLU",14,gold,True)
    down(500,1174,1204,gold)
    box(72,1204,856,84,ink)
    label(500,1229,"线性输出  256 → 1    ·    恢复物理量纲",13,"#BCD3EA")
    label(500,1263,"每个目标位置的当前天顶湿延迟   ZWD    /    Q × 1  (mm)",17,"white",True)
    fig.savefig(FIG_DIR/"space_architecture.png",dpi=220)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(FIG_DIR/"space_architecture.pdf")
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
