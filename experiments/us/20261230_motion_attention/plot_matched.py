"""The same covariance, different nonlinear information and cross-law responses."""

import numpy as np
from plot_control import NETS, networks, forest
from plot_style import PALE, WHITE, csv, finish, frame, head


def matched():
    f = frame(3.05)
    head(f, 0.012, 0.941, "(a)  Retrained on each law")
    head(f, 0.515, 0.941, "(b)  Direction removed at inference")
    networks(f, 0.842, 0.5)
    a = f.add_axes([0.114, 0.213, 0.351, 0.531])
    forest(
        a,
        ["Mixture", "Sum", "Difference"],
        (-5.6, 0.72),
        [-5, -4, -3, -2, -1, 0],
        "S minus U (mm²)",
    )
    a.axhline(1.5, c=PALE, lw=0.85)
    primary = csv("matched/primary").set_index(["backbone", "law"])
    b = f.add_axes([0.635, 0.213, 0.334, 0.531])
    forest(
        b,
        ["Mixture", "Sum"],
        (-1.21, 5.26),
        [-1, 0, 1, 2, 3, 4, 5],
        "Change in excess MSE (mm²)",
    )
    z = (
        csv("matched/means")
        .query("h==0 and fit=='M' and output=='point'")
        .groupby(["backbone", "test", "arm"])
        .excess.mean()
        .unstack()
    )
    for j, (name, _, color, marker) in enumerate(NETS):
        for i, key in enumerate(["M", "G", "M-G"]):
            v = primary.loc[(name, key)]
            y = i + 0.33 * (j - 0.5)
            a.errorbar(
                v.effect,
                y,
                xerr=np.array([[v.effect - v.lo], [v.hi - v.effect]]),
                color=color,
                fmt=marker,
                elinewidth=1.55,
                mew=1.25,
                capsize=3,
                ms=5.45,
            )
        for i, key in enumerate(["M", "G"]):
            v = z.loc[(name, key)]
            x = v["zero"] - v["signed"]
            y = i + 0.36 * (j - 0.5)
            b.plot([0, x], [y, y], color=color, lw=1.5)
            b.plot(
                x,
                y,
                color=color,
                mew=1.3,
                ms=5.7,
                marker=marker,
                mfc=color if i == 0 else WHITE,
            )
            b.text(
                x - 0.19 if i == 0 else 0.21,
                y - 0.125,
                f"{x:+.2f}",
                ha="right" if i == 0 else "left",
                va="center",
                color=color,
                weight="bold",
                size=8.05,
            )
    finish(f, 5)


if __name__ == "__main__":
    matched()
