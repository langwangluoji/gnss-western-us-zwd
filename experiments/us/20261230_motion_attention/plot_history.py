"""The cost of compressing a history to one posterior motion probability."""

import numpy as np
from matplotlib.lines import Line2D
from plot_style import TEAL, RUST, INK, PALE, SLATE, csv, frame, head, grid, finish


def draw():
    f = frame(2.94)
    head(f, 0.018, 0.947, "(a)  Point value")
    head(f, 0.522, 0.947, "(b)  Spatial difference")
    markers = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            mfc="white",
            mec=RUST,
            mew=1.45,
            ms=5,
            label="Upper bound using direction probability",
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="s",
            mfc=TEAL,
            mec=TEAL,
            ms=4.6,
            label="Optimum using all shared reports",
        ),
    ]
    f.legend(
        handles=markers,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.85),
        handletextpad=0.25,
        columnspacing=1.5,
    )
    data = csv("scalar/means")
    ix = [(h, m) for h in (0, 6) for m in ("block", "spread")]
    for j, t in enumerate(("point", "pair")):
        a = f.add_axes([0.136 + 0.5 * j, 0.192, 0.348, 0.578])
        p = data[data.output == t].set_index(["h", "mask"]).loc[ix]
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0, pad=3.8, colors=INK)
        a.set(
            xlim=(50, 107),
            xticks=np.arange(50, 101, 10),
            ylim=(3.5, -0.5),
            yticks=range(4),
            yticklabels=["0 h  Block", "0 h  Spread", "6 h  Block", "6 h  Spread"],
            xlabel="Useful response (%)",
        )
        grid(a, "x")
        a.axhline(1.5, color=PALE, lw=0.85)
        for i, r in enumerate(p.itertuples()):
            left, right = 100 * r.squares_fraction, 100 * r.affine_fraction
            a.hlines(i, left, right, lw=2.25, color=SLATE)
            a.plot(left, i, "o", ms=4.5, mfc="white", mec=RUST, mew=1.42)
            a.plot(right, i, "s", ms=4.55, color=TEAL)
            a.text(
                left - 2.1,
                i,
                f"{left:.1f}",
                ha="right",
                va="center",
                size=8.15,
                color=RUST,
            )
            a.text(
                right + 2.1,
                i,
                f"{right:.1f}",
                ha="left",
                va="center",
                size=8.15,
                color=TEAL,
                weight="bold",
            )
    finish(f, 18)


if __name__ == "__main__":
    draw()
