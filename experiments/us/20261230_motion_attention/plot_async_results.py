"""Contrasts for the independently registered two-endpoint experiment."""

import numpy as np
from plot_control import NETS, forest, networks
from plot_style import PALE, csv, finish, frame, head


def draw():
    f = frame(3.04)
    head(f, 0.013, 0.947, "(a)  Three staggered reports per site")
    head(f, 0.52, 0.947, "(b)  Two vs. four endpoints")
    networks(f, 0.85, 0.5)
    a = f.add_axes([0.157, 0.186, 0.312, 0.594])
    b = f.add_axes([0.656, 0.186, 0.321, 0.594])
    forest(
        a,
        ["Four-endpoint S", "Two-endpoint U", "Native"],
        (-6.2, 0.34),
        np.arange(-6, 1),
        "Change in excess MSE (mm²)",
    )
    forest(
        b,
        ["Staggered", "Block", "Spread", "No motion"],
        (-3.65, 1.05),
        [-3, -2, -1, 0, 1],
        "Change in excess MSE (mm²)",
    )
    b.axhspan(2.5, 3.5, color="#FFF1E7", zorder=-2)
    b.axhline(2.5, color=PALE, lw=0.65)
    estimates = csv("pair_read_results/primary")
    other = (
        csv("pair_read_results/means")
        .query("h==0 and output=='point'")
        .groupby(["backbone", "law", "mask", "arm"])
        .excess.mean()
        .unstack()
    )
    effects = other.pair_S - other.rectangle
    conditions = [
        ("M", "staggered3"),
        ("M", "block"),
        ("M", "spread"),
        ("still", "staggered3"),
    ]
    for (net, _, color, marker), dy in zip(NETS, [-0.142, 0.142]):
        p = (
            estimates[estimates.backbone == net]
            .set_index("control")
            .loc[["rectangle", "pair_U", "native"]]
        )
        a.errorbar(
            p.effect,
            np.arange(3) + dy,
            xerr=np.stack([p.effect - p.lo, p.hi - p.effect]),
            fmt=marker,
            color=color,
            ms=4.8,
            capsize=2.8,
            elinewidth=1.45,
        )
        x = effects.loc[net].loc[conditions]
        y = np.arange(4) + dy
        b.hlines(y, 0, x, color=color, lw=1.65)
        b.plot(x, y, marker, color=color, ms=4.8)
    finish(f, 15)


if __name__ == "__main__":
    draw()
