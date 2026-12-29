"""Population gains and an artificial query-boundary test, drawn from public tables."""

import numpy as np
from matplotlib.lines import Line2D
from plot_style import (
    BLUE,
    TEAL,
    SLATE,
    INK,
    RUST,
    WHITE,
    csv,
    finish,
    frame,
    grid,
    head,
)


def cubic():
    f = frame(2.92)
    head(f, 0.012, 0.944, "(a)  Staggered reports")
    head(f, 0.529, 0.944, "(b)  Weak directional evidence")
    a = f.add_axes([0.148, 0.21, 0.315, 0.535])
    stats = (
        csv("cubic/summary")
        .query("h==0 and target=='point' and mask=='staggered3'")
        .set_index("statistic")
    )
    g = (
        csv("integral/projection")
        .query("h==0 and target=='point' and mask=='staggered3'")
        .gain.item()
    )
    labels = ["Four reports", "Two reports", "Precision"]
    a.set(
        yticks=np.arange(3),
        yticklabels=labels,
        xlim=(-0.6, 16.7),
        xticks=[0, 4, 8, 12, 16],
        ylim=(2.53, -0.56),
        xlabel="Gain over linear prediction (mm²)",
    )
    grid(a, "x")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0, pad=5, colors=INK)
    a.axvline(g, color=RUST, lw=1.2, ls="--")
    a.text(
        g - 0.52, 0, "Bayes\n15.36", va="center", ha="right", color=RUST, fontsize=8.2
    )
    for i, key in enumerate(["rectangle", "pair", "precision"]):
        row = stats.loc[key]
        a.plot([row.shifted, row.free], [i, i], lw=2, c=SLATE, zorder=1)
        a.plot(
            row.free,
            i,
            "o",
            ms=7,
            mfc=WHITE,
            mec=TEAL,
            mew=1.6,
            label="Free read" if i == 0 else None,
        )
        a.plot(
            row.shifted,
            i,
            "s",
            ms=4.6 if i == 0 else 5.2,
            c=BLUE,
            label="Shifted read" if i == 0 else None,
        )
        if i:
            a.text(
                row.free,
                i - 0.19,
                f"{row.free:.2f}",
                va="bottom",
                ha="center",
                size=8.0,
                color=TEAL,
            )
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.38, 1.015),
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.15,
    )
    b = f.add_axes([0.63, 0.21, 0.336, 0.535])
    data = csv("integral/aperture")
    x = np.arange(len(data))
    for key, lab, color, mark in [
        ("free", "Free read", TEAL, "o"),
        ("shifted", "Shifted read", BLUE, "s"),
    ]:
        b.plot(x, 100 * data[key] / data.gain, c=color, marker=mark, lw=1.65, ms=5.5)
    b.set(
        xticks=x,
        xticklabels=["0.125", "0.25", "0.5", "1"],
        xlim=(-0.13, 3.17),
        ylim=(20, 110),
        yticks=[20, 40, 60, 80, 100],
        xlabel="Axial width (%)",
        ylabel="Bayes gain recovered (%)",
    )
    grid(b)
    b.text(
        0.125, 0.83, "Free read", transform=b.transAxes, c=TEAL, va="top", weight="bold"
    )
    b.text(
        0.125,
        0.35,
        "Shifted read",
        transform=b.transAxes,
        c=BLUE,
        va="bottom",
        weight="bold",
    )
    finish(f, 16)


def continuity():
    f = frame(3.15)
    data = (
        csv("continuity/summary")
        .query("h==0 and metric=='mean'")
        .set_index(["k", "model"])
    )
    curves = [
        ("attention", "Transformer", BLUE, "o", False),
        ("attention_S", "Transformer S", BLUE, "o", True),
        ("111", "Graph 111", TEAL, "s", False),
        ("111_S", "Graph 111 S", TEAL, "s", True),
    ]
    cols = ["at100m_median", "at10m_median", "at1m_median", "at01m_median"]
    handles = []
    for j, (k, title) in enumerate(
        [(16, "(a)  The 16th neighbor changes"), (64, "(b)  The 64th neighbor changes")]
    ):
        a = f.add_axes([0.112 + 0.478 * j, 0.193, 0.37, 0.536])
        head(f, 0.027 + 0.48 * j, 0.943, title)
        a.set_yscale("log")
        x = np.arange(4)
        a.set(
            xticks=x,
            xticklabels=["100", "10", "1", "0.1"],
            xlim=(-0.14, 3.16),
            xlabel="Distance to boundary (m)",
            ylim=(7e-6, 0.21) if j == 0 else (5e-4, 0.082),
        )
        if not j:
            a.set_ylabel("Median gap (mm)")
        a.set_yticks(
            [1e-5, 1e-4, 1e-3, 1e-2, 1e-1] if j == 0 else [0.001, 0.003, 0.01, 0.03],
            ["0.00001", "0.0001", "0.001", "0.01", "0.1"]
            if j == 0
            else ["0.001", "0.003", "0.01", "0.03"],
        )
        a.minorticks_off()
        grid(a)
        for model, lab, col, marker, signed in curves:
            y = data.loc[(k, model), cols].values.astype(float)
            style = dict(
                marker=marker,
                ls="--" if signed else "-",
                ms=5.1 if signed else 5.3,
                lw=1.5,
                c=col,
                mfc=WHITE if signed else col,
                mew=1.1,
            )
            if not j:
                handles.append(Line2D([], [], label=lab, **style))
            a.plot(x, y, **style)
    f.legend(
        handles=handles,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.516, 0.84),
        columnspacing=1.35,
        handlelength=2,
        handletextpad=0.4,
    )
    finish(f, 17)


if __name__ == "__main__":
    cubic()
    continuity()
