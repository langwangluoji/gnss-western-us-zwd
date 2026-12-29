"""Conditional response to the 32 mask-exclusive reports, at issue time."""

import numpy as np
from matplotlib.lines import Line2D
from plot_control import NETS, forest
from plot_style import INK, PALE, csv, frame, head, finish


def draw():
    f = frame(3.16)
    head(f, 0.012, 0.95, "(a)  End-to-end estimates")
    head(f, 0.506, 0.95, "(b)  Frozen component swaps")
    handles = [
        Line2D(
            [0],
            [0],
            color=c,
            marker=shape,
            linestyle="none",
            markersize=5.1,
            label=title,
        )
        for _, title, c, shape in (*NETS, ("both", "Covariance model", INK, "D"))
    ]
    f.legend(
        handles=handles,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 0.858),
        handletextpad=0.22,
        columnspacing=1.25,
    )
    a, b = [
        f.add_axes([left, 0.157, w, 0.61])
        for left, w in ((0.136, 0.318), (0.635, 0.333))
    ]
    forest(
        a,
        ["Native", "Unsigned", "Signed"] * 2,
        (-0.15, 6.1),
        np.arange(0, 7, 1),
        "Useful response (%)",
    )
    forest(
        b,
        ["Gate only", "Read only", "Both"] * 2,
        (-3, 102),
        [0, 25, 50, 75, 100],
        "Useful response (%)",
    )
    for ax in (a, b):
        ax.axhline(2.5, color=PALE, lw=0.85)
        for y, name in ((1, "Block"), (4, "Spread")):
            ax.text(
                -0.342,
                y,
                name,
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                rotation=90,
                weight="bold",
                size=8.1,
            )
    data = csv("innovation/summary").query(
        "output=='point' and h==0 and metric=='fraction'"
    )
    swaps = csv("crossed/means").query("output=='point' and h==0")

    def dot(axis, y, x, lo, hi, col, marker):
        axis.errorbar(
            x * 100,
            y,
            xerr=np.array([[x - lo], [hi - x]]) * 100,
            fmt=marker,
            ms=4.4,
            mec="white",
            mew=0.5,
            color=col,
            lw=1.5,
            capsize=2.2,
        )

    for j, mask in enumerate(("block", "spread")):
        d = data[data["mask"] == mask].set_index(["backbone", "arm"])
        z = swaps[swaps["mask"] == mask].set_index(["backbone", "read", "gate"])
        for (method, _, col, marker), dy in zip(NETS, (-0.14, 0.14)):
            for i, arm in enumerate(("native", "unsigned", "signed")):
                r = d.loc[(method, arm)]
                dot(a, 3 * j + i + dy, r.estimate, r.lo, r.hi, col, marker)
            for i, (read, gate) in enumerate(
                [("network", "full"), ("covariance", "network")]
            ):
                r = z.loc[(method, read, gate)]
                dot(
                    b,
                    3 * j + i + dy,
                    r.fraction,
                    r.fraction_lo,
                    r.fraction_hi,
                    col,
                    marker,
                )
        r = z.loc[("both", "covariance", "shared")]
        dot(b, 3 * j + 2, r.fraction, r.fraction_lo, r.fraction_hi, INK, "D")
    finish(f, 12)


if __name__ == "__main__":
    draw()
