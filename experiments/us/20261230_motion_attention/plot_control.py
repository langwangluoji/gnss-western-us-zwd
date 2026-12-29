"""Paired analytic and simulated evidence. Uses published aggregate tables."""

import numpy as np
from matplotlib.lines import Line2D
from plot_style import (
    BLUE,
    TEAL,
    SLATE,
    INK,
    RUST,
    PALE,
    csv,
    finish,
    frame,
    grid,
    head,
)

NETS = (("attention", "Transformer", BLUE, "o"), ("111", "Graph 111", TEAL, "s"))


def networks(f, y=0.94, x=0.771):
    handles = [
        Line2D(
            [0],
            [0],
            color=c,
            marker=shape,
            linestyle="none",
            markersize=5.25,
            label=title,
        )
        for _, title, c, shape in NETS
    ]
    f.legend(
        handles=handles,
        ncol=2,
        loc="center",
        bbox_to_anchor=(x, y),
        handletextpad=0.18,
        columnspacing=1.1,
    )


def width():
    f = frame(2.69)
    z = csv("ambiguity/width").query("h==0")
    for j, (left, title) in enumerate(
        [(0.074, "(a)  Direction evidence"), (0.409, "(b)  Prediction value")]
    ):
        a = f.add_axes([left, 0.207, 0.234, 0.635])
        head(f, left - 0.054, 0.945, title)
        grid(a)
        x = z.width.to_numpy() * 100
        a.set_xscale("symlog", linthresh=0.45, linscale=0.71)
        a.set_xlim(-0.04, 115)
        xt = [0, 0.5, 2, 10, 100]
        a.set_xticks(xt, ["0", "0.5", "2", "10", "100"])
        a.minorticks_off()
        a.set_xlabel("Axial width (%)")
        if j == 0:
            y = 100 * z.evidence
            a.errorbar(
                x,
                y,
                yerr=100 * z.evidence_se,
                color=BLUE,
                marker="o",
                ms=3.6,
                lw=1.4,
                capsize=1.9,
            )
            a.set(
                yticks=range(50, 101, 10), ylim=(47, 104), ylabel="Bayes accuracy (%)"
            )
            a.annotate(
                "71.5%",
                xy=(1, y.loc[z.width == 0.01].iloc[0]),
                xytext=(3.3, 65),
                size=8.4,
                color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7),
            )
        else:
            for k, col, mark, ls in [
                ("observable", TEAL, "o", "-"),
                ("ambiguous", RUST, "^", "--"),
            ]:
                a.errorbar(
                    x,
                    z[k],
                    yerr=z[k + "_se"],
                    color=col,
                    marker=mark,
                    ms=3.3,
                    lw=1.45,
                    capsize=1.7,
                    ls=ls,
                )
            a.text(
                3.3, 26.7, "Available", ha="left", color=TEAL, weight="bold", size=8.1
            )
            a.text(0.07, 24.3, "Hidden", ha="left", color=RUST, weight="bold", size=8.1)
            a.set(
                yticks=range(0, 41, 10), ylim=(-2.2, 40), ylabel="MSE reduction (mm²)"
            )
    head(f, 0.683, 0.945, "(c)  Fixed station layout")
    a = f.add_axes([0.744, 0.207, 0.241, 0.635])
    q = csv("ambiguity/cue").query("axis=='along'")
    grid(a)
    a.axvline(75, color=SLATE, lw=0.8, ls=":")
    a.axhline(q.equal.iloc[0], color=SLATE, ls="--", lw=1)
    a.plot(q.accuracy * 100, q["map"], color=RUST, lw=1.5, marker="^", ms=3.7)
    a.plot(q.accuracy * 100, q.posterior, color=TEAL, lw=1.5, marker="o", ms=3.4)
    a.set(
        xlim=(49, 101),
        ylim=(-3, 76),
        xticks=[50, 60, 75, 90, 100],
        yticks=[0, 20, 40, 60],
        xlabel="Bayes accuracy (%)",
        ylabel="Cost above known sign (mm²)",
    )
    a.text(76.5, 66, "75%", color=SLATE, weight="bold")
    a.text(62.6, 62.0, "Hard", color=RUST, weight="bold")
    a.text(98, 39.6, "Equal", color=SLATE, weight="bold", ha="right")
    a.text(52, 8.4, "Posterior", color=TEAL, weight="bold")
    finish(f, 3)


def forest(a, labels, xlim, ticks, xlabel):
    grid(a, "x")
    a.spines["left"].set_visible(False)
    a.set(
        ylim=(len(labels) - 0.5, -0.5),
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        xlim=xlim,
        xticks=ticks,
        xlabel=xlabel,
    )
    a.tick_params(axis="y", colors=INK, length=0, pad=5)
    a.axvline(0, color=SLATE, lw=0.95, zorder=1)


def paired():
    f = frame(2.95)
    head(f, 0.015, 0.951, "(a)  Signed model vs. controls")
    head(f, 0.514, 0.951, "(b)  Frozen intervention")
    networks(f, 0.852, 0.5)
    a = f.add_axes([0.153, 0.185, 0.309, 0.595])
    b = f.add_axes([0.676, 0.185, 0.299, 0.595])
    forest(
        a,
        ["Point vs. U", "Point vs. base", "Pair vs. U", "Pair vs. base"],
        (-5.35, 0.32),
        [-5, -4, -3, -2, -1, 0],
        "Change in excess MSE (mm²)",
    )
    forest(
        b,
        ["Posterior gate", "Zero gate", "Remove read", "Reverse gate"],
        (-4.6, 12.6),
        [-4, 0, 4, 8, 12],
        "Change in point excess MSE (mm²)",
    )
    for unit in (a, b):
        unit.axhline(1.5, color=PALE, lw=0.6)
    data = csv("synthetic/primary")
    aux = (
        csv("synthetic/main_overrides")
        .query("h==0")
        .groupby(["backbone", "change"])
        .delta.mean()
    )
    for (key, _, col, mark), dy in zip(NETS, [-0.143, 0.143]):
        ys = np.arange(4) + dy
        keys = [(k, t) for k in ("point", "pair") for t in ("unsigned", "native")]
        p = data[data.backbone == key].set_index(["output", "control"]).loc[keys]
        a.errorbar(
            p.effect,
            ys,
            xerr=np.stack([p.effect - p.lo, p.hi - p.effect]),
            fmt=mark,
            color=col,
            ms=4.6,
            capsize=2.65,
            lw=1.45,
            elinewidth=1.35,
        )
        v = aux.loc[key].loc[["posterior", "zero", "remove", "reverse"]]
        b.hlines(ys, 0, v, lw=1.6, color=col)
        b.plot(v, ys, mark, color=col, ms=4.8)
    finish(f, 4)


def interval():
    f = frame(2.95)
    head(f, 0.014, 0.944, "(a)  Coverage in the direction mixture")
    head(f, 0.573, 0.944, "(b)  Effect of a varying spread")
    a = f.add_axes([0.084, 0.20, 0.395, 0.58])
    grid(a)
    r = csv("uncertainty/scores").query("world=='M' and h==0 and output=='off'")
    a.axhline(90, ls="--", lw=1, color=SLATE)
    a.axvline(3.65, color=PALE, lw=0.7)
    for name, title, col, marker, dy in [
        ("constant", "Fixed Gaussian", RUST, "^", -0.075),
        ("mixture", "Exact mixture", TEAL, "o", 0.075),
    ]:
        v = r[r.model == name].set_index("quartile").loc[[1, 2, 3, 4, 0]].coverage * 100
        pos = np.array([0, 1, 2, 3, 4.35]) + dy
        a.plot(
            pos[:4], v.iloc[:4], lw=1.55, color=col, marker=marker, ms=5, label=title
        )
        a.plot(pos[4], v.iloc[4], marker, ms=5, color=col)
    a.text(2.7, 84.1, "85.6%", ha="center", weight="bold", color=RUST)
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.008),
        ncol=2,
        columnspacing=0.85,
        handlelength=1.4,
        handletextpad=0.48,
    )
    a.set(
        xticks=[0, 1, 2, 3, 4.35],
        xticklabels=["Q1", "Q2", "Q3", "Q4", "All"],
        ylabel="90% interval coverage (%)",
        xlabel="Standardized separation quartile",
        yticks=[84, 86, 88, 90, 92, 94],
        ylim=(83.4, 94),
        xlim=(-0.38, 4.78),
    )
    b = f.add_axes([0.679, 0.20, 0.292, 0.58])
    forest(
        b,
        ["Mixture", "Gaussian"],
        (-13, 12),
        [-10, -5, 0, 5, 10],
        r"Log loss change ($10^{-3}$ nats)",
    )
    x = csv("uncertainty/intervals").set_index("world")
    for i, (name, col) in enumerate([("M", TEAL), ("G", RUST)]):
        row = x.loc[name] * 1000
        b.errorbar(
            row.effect,
            i,
            xerr=[[row.effect - row.lo], [row.hi - row.effect]],
            fmt="o",
            ms=5.7,
            color=col,
            elinewidth=1.9,
            capsize=4,
        )
        b.text(
            row.effect,
            i - 0.22,
            f"{row.effect:+.2f}".replace("-", "−"),
            va="center",
            ha="center",
            color=col,
            weight="bold",
        )
    b.text(
        0.5,
        1.13,
        "Moment Gaussian minus fixed",
        size=8.2,
        color=SLATE,
        ha="center",
        va="center",
        transform=b.transAxes,
    )
    finish(f, 8)


def stress():
    f = frame(2.92)
    head(f, 0.02, 0.945, "(a)  Signed read vs. native")
    head(f, 0.535, 0.945, "(b)  Gate removed vs. intact")
    networks(f, 0.848, 0.514)
    d = (
        csv("synthetic/stress_scores")
        .query("h==0")
        .groupby(["backbone", "shift", "arm"])
        .point.mean()
        .unstack()
    )
    base = d.signed - d.native
    frozen = (
        csv("synthetic/stress_overrides")
        .query("h==0 and change=='zero'")
        .groupby(["backbone", "shift"])
        .delta.mean()
    )
    order = ["fast", "diagonal", "short", "still"]
    for i, col_data in enumerate((base, frozen)):
        a = f.add_axes([0.138 + i * 0.505, 0.19, 0.334, 0.584])
        forest(
            a,
            ["27 km/h", "45° shift", "4 h lifetime", "No motion"],
            (-9, 8),
            [-8, -4, 0, 4, 8],
            "Change in point excess MSE (mm²)",
        )
        for (tag, _, col, mark), dy in zip(NETS, [-0.125, 0.125]):
            v = col_data.loc[tag].loc[order]
            pos = np.arange(4) + dy
            a.hlines(pos, 0, v, lw=1.6, color=col)
            a.plot(v, pos, mark, ms=4.8, color=col)
        a.axhspan(2.5, 3.5, color="#FFF1E7", zorder=-2)
    finish(f, 10)


if __name__ == "__main__":
    width()
    paired()
    interval()
    stress()
