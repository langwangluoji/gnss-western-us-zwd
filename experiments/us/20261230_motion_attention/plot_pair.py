"""Fixed report counts with and without a complete rectangle."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from asynchronous import schedules, rectangles
from plot_style import (
    frame,
    head,
    finish,
    grid,
    csv,
    INK,
    SLATE,
    BLUE,
    PALE,
    RUST,
    TEAL,
    WHITE,
)


def asynchronous():
    f = frame(2.92)
    masks = schedules(700, 3)
    order = np.argsort(np.argmax(masks["grouped"][:, ::-1], 1), kind="stable")[::-1]
    for j, (key, mask) in enumerate(masks.items()):
        header = ["(a)  Grouped reports", "(b)  Staggered reports"][j]
        left = 0.074 + j * 0.258
        head(f, left - 0.047 + 0.02 * j, 0.945, header)
        n = rectangles(mask)["all_rectangles"]
        f.text(
            left + 0.098,
            0.841,
            f"{n} rectangles",
            color=RUST if not n else SLATE,
            ha="center",
            va="center",
            weight="bold",
        )
        a = f.add_axes([left, 0.211, 0.202, 0.552])
        x = mask[order].astype(int)
        a.pcolormesh(
            x, cmap=ListedColormap(["#E5EDF1", BLUE]), edgecolors=WHITE, linewidth=0.53
        )
        for y in (4, 8, 12):
            a.axhline(y, color=INK, alpha=0.65, lw=0.6)
        if j == 0:
            ii = np.where(x[0])[0]
            a.add_patch(
                Rectangle(
                    (ii[0] + 0.04, 0.04),
                    ii[1] - ii[0] + 0.92,
                    1.92,
                    ec=RUST,
                    fill=False,
                    lw=1.65,
                )
            )
            a.set_ylabel("Station", labelpad=1.3)
        a.set_ylim(16, 0)
        a.set_xticks([0.5, 4.5, 8.5, 12.5], ["−12", "−8", "−4", "0"])
        a.set_yticks([0.5, 7.5, 15.5], [1, 8, 16])
        a.set_xlabel("Time (h)")
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    head(f, 0.572, 0.945, "(c)  Learned use of the sign")
    a = f.add_axes([0.701, 0.211, 0.266, 0.552])
    labels = ["3 grouped", "3 staggered", "2 grouped", "2 staggered"]
    tags = ["grouped3", "staggered3", "grouped2", "staggered2"]
    a.set(
        xlim=(-2.0, 40.3),
        xticks=[0, 10, 20, 30, 40],
        yticks=range(4),
        yticklabels=labels,
        ylim=(3.48, -0.46),
        xlabel="Gain recovered (%)",
    )
    a.tick_params(axis="y", length=0, pad=4, colors=INK)
    a.spines["left"].set_visible(False)
    grid(a, "x")
    a.axhline(1.5, lw=0.72, color=PALE)
    gate = csv("pair_read_results/gate/summary")
    handles = []
    for read, name, shape, c in [
        ("rectangle", "Four endpoints", "s", RUST),
        ("pair", "Two endpoints", "o", TEAL),
    ]:
        z = (
            gate[gate["read"] == read]
            .pivot(index="mask", columns="seed", values="recovery")
            .loc[tags]
            .values
            * 100
        )
        handles.append(
            Line2D([0], [0], label=name, marker=shape, color=c, ls="", ms=4.8)
        )
        for pos, row in enumerate(z):
            h = pos + (-0.12 if read == "rectangle" else 0.12)
            a.plot(row, [h, h], c=c, lw=1.7)
            a.plot(
                row, [h, h], marker=shape, ls="", color=c, ms=4.4, markeredgewidth=0.6
            )
    f.legend(
        handles=handles,
        loc="center",
        ncol=2,
        bbox_to_anchor=(0.774, 0.842),
        handletextpad=0.12,
        columnspacing=0.62,
    )
    finish(f, 14)


if __name__ == "__main__":
    asynchronous()
