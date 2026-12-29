"""Report actual GNSS development contrasts separately from frozen interventions."""

import numpy as np
from matplotlib.lines import Line2D

from plot_control import NETS, networks, forest
from plot_style import (
    frame,
    head,
    grid,
    csv,
    finish,
    TEAL,
    BLUE,
    RUST,
    SLATE,
    PALE,
    INK,
    WHITE,
)


def real():
    f = frame(3.21)
    head(f, 0.015, 0.942, "(a)  Retrained signed read")
    head(f, 0.515, 0.942, "(b)  Direction removed at inference")
    networks(f, 0.839, 0.51)
    a = f.add_axes([0.138, 0.196, 0.328, 0.541])
    z = (
        csv("real_results/ci")
        .query("endpoint=='now' and sampling=='two_way'")
        .set_index("name")
    )
    forest(
        a,
        ["S vs. U", "S vs. base"],
        (-0.156, 0.156),
        [-0.1, 0, 0.1],
        "RMSE change (mm)",
    )
    a.axhline(0.5, color=PALE, lw=0.7)
    for j, (b, title, c, s) in enumerate(NETS):
        for i, key in enumerate([b + "_U", b]):
            row = z.loc[b + "_S-" + key]
            y = i - 0.196 + j * 0.392
            a.errorbar(
                row.estimate,
                y,
                xerr=[[row.estimate - row.sim_lo], [row.sim_hi - row.estimate]],
                fmt=s,
                color=c,
                mew=1.2,
                elinewidth=1.45,
                capsize=3,
                ms=5.5,
            )
    b = f.add_axes([0.662, 0.196, 0.314, 0.541])
    forest(
        b,
        ["Agree", "Intermediate", "Oppose", "All at +6 h"],
        (-0.027, 0.084),
        [-0.02, 0, 0.02, 0.04, 0.06, 0.08],
        "RMSE change (mm)",
    )
    # Color/shape identify fitted models, joining lines carry no time uncertainty.
    b.axhline(2.5, lw=0.75, color=PALE)
    cond = (
        csv("real_diagnostics/actions")
        .query("action=='no_odd'")
        .groupby(["model", "group", "h"])
        .macro_delta_mm.mean()
    )
    for j, (net, _, c, s) in enumerate(NETS):
        for i, label in enumerate(("agree", "intermediate", "oppose", "all")):
            y = i - 0.148 + j * 0.296
            x = cond.loc[net + "_S", label, 6 if i == 3 else 0]
            b.plot([0, x], [y, y], color=c, lw=1.55)
            b.plot(
                x,
                y,
                marker=s,
                ms=5.5,
                c=c,
                markerfacecolor=c if i != 3 else WHITE,
                mew=1.25,
            )
    finish(f, 7)


def spatial():
    f = frame(3.23)
    head(f, 0.011, 0.945, "(a)  Station differences")
    head(f, 0.512, 0.945, "(b)  Predictive interval coverage")
    a = f.add_axes([0.097, 0.203, 0.35, 0.53])
    y = (
        csv("real_results/contrast_pairs")
        .query("model=='111' and seed==0 and layout=='pooled' and scale=='centred'")
        .sort_values("hi")
    )
    p = np.arange(3)
    grid(a)
    for tag, vals, style, col in [
        ("Semivariance ratio", y.semivariance_ratio, "o", TEAL),
        ("Cosine", y.alignment, "s", BLUE),
    ]:
        a.plot(p, 100 * vals, lw=1.5, c=col, marker=style, ms=5.7, label=tag)
    a.set(
        ylim=(30, 83),
        yticks=[30, 40, 50, 60, 70, 80],
        xlim=(-0.24, 2.27),
        xticks=p,
        xticklabels=["0–25", "25–75", "75–150"],
        ylabel="Statistic × 100",
        xlabel="Pair separation (km)",
    )
    for j, v in enumerate(y.semivariance_ratio):
        a.text(
            j,
            100 * v - 3,
            f"{100 * v:.1f}",
            ha="center",
            va="top",
            size=8.1,
            color=TEAL,
            weight="bold",
        )
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.52, 1.02),
        ncol=2,
        columnspacing=0.95,
        handlelength=1.3,
        handletextpad=0.35,
    )
    b = f.add_axes([0.659, 0.203, 0.311, 0.53])
    b.spines["left"].set_visible(False)
    b.set(
        yticks=range(4),
        yticklabels=["Point, 0 h", "Pair, 0 h", "Pair, +6 h", "0 to +6 h"],
        ylim=(3.48, -0.52),
        xlim=(86, 100.5),
        xticks=[86, 90, 94, 98],
        xlabel="Coverage (%)",
    )
    grid(b, "x")
    b.tick_params(axis="y", length=0, pad=5, colors=INK)
    b.axvline(90, color=RUST, ls="--", lw=1.05)
    point = (
        csv("real_diagnostics/marginals")
        .query("model=='111' and period=='now' and seed=='both'")
        .coverage90.iloc[0]
    )
    corr = (
        csv("real_diagnostics/differences")
        .query("model=='111'")
        .pivot(index="contrast", columns="law", values="coverage90")
    )
    b.plot(100 * point, 0, marker="o", ms=6, c=TEAL)
    for j, key in enumerate(("near0", "near6_all", "same06"), 1):
        x = 100 * corr.loc[key, "native"]
        v = 100 * corr.loc[key, "independent"]
        b.plot([x, v], [j, j], c="#ABBEC6", lw=1.65)
        b.plot(v, j, "s", ms=5.1, c=SLATE, mfc=WHITE, mew=1.25)
        b.plot(x, j, "o", ms=5.9, c=TEAL)
    b.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=5.4, c=TEAL, label="Fitted"),
            Line2D(
                [],
                [],
                marker="s",
                ls="",
                ms=5.0,
                c=SLATE,
                mfc=WHITE,
                mew=1.25,
                label="Independent",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.44, 1.02),
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.18,
    )
    finish(f, 13)


if __name__ == "__main__":
    real()
    spatial()
