"""Figs 1, 2 and 9: field symmetry, two backbones, and the cue experiment."""

import numpy as np
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.linalg import solve_triangular

from plot_style import (
    BLUE,
    RUST,
    SLATE,
    TEAL,
    INK,
    WHITE,
    PALE,
    frame,
    head,
    grid,
    csv,
    finish,
)
from world import VELOCITY, blocks, covariance, draw, layout, reports


def example():
    g = layout(400, "line", "block")
    x, _ = g.locations()
    batch = draw(g, [90172, 400], 128)
    y = reports(g, batch.obs)[0]
    c = blocks(g)[0]
    np.testing.assert_array_equal(c, blocks(g, -VELOCITY)[0])
    root = np.linalg.cholesky(c)
    z = solve_triangular(root, y, lower=True)
    u = np.linspace(-180, 180, 301)
    a, b = np.meshgrid(u, u)
    pts = np.stack([a, b, np.zeros_like(a)], -1).reshape(-1, 3)
    parts = []
    for query in np.array_split(pts, 60):
        v = [
            solve_triangular(
                root, covariance(query, x, sign * VELOCITY).T, lower=True
            ).T
            for sign in [1, -1]
        ]
        parts.append(
            np.column_stack(
                (v[0] @ z, v[1] @ z, np.linalg.norm((v[0] - v[1]) / 2, axis=1))
            )
        )
    p, q, d = np.concatenate(parts, axis=0).T.reshape(3, len(u), len(u))
    np.testing.assert_allclose(p, q[:, ::-1], atol=1e-10)
    assert d[:, len(u) // 2].max() == 0
    return p, q, d, g


def fields():
    p, q, d, g = example()
    f = frame(2.85)
    seq = colors.LinearSegmentedColormap.from_list(
        "wet", ["#F7FBF8", "#C2E8D9", "#52B99B", "#0E7E78", "#093D55"]
    )
    div = colors.LinearSegmentedColormap.from_list(
        "center",
        ["#DA7341", "#FCFBF6", "#D4EEF0", "#99D1D9", "#55A4C4", "#2769A0", "#0B355C"],
    )
    assert p.min() >= -10 and p.max() <= 50 and d.max() ** 2 <= 50
    for i, (image, title) in enumerate(
        zip(
            [p, q, d**2],
            [
                "(a)  Eastward motion",
                "(b)  Westward motion",
                "(c)  Value of knowing direction",
            ],
        )
    ):
        x = 0.059 + 0.316 * i
        head(f, x, 0.946, title)
        a = f.add_axes([x, 0.253, 0.276, 0.63])
        art = a.imshow(
            image,
            extent=(-180, 180, -180, 180),
            origin="lower",
            cmap=div if i < 2 else seq,
            vmin=-10 if i < 2 else 0,
            vmax=50,
        )
        a.plot([0, 0], [-180, 180], color=INK, lw=0.75, alpha=0.8)
        a.scatter(
            *g.xy.T, marker="o", s=12, c=WHITE, edgecolor=INK, linewidth=0.67, zorder=3
        )
        a.set(xticks=[-150, 0, 150], yticks=[-150, 0, 150])
        if i == 0:
            a.set_ylabel("Northing (km)", labelpad=1.5)
        else:
            a.set(yticklabels=[])
        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.55)
            spine.set_color("#B4C2C7")
        if i == 1:
            c = f.colorbar(
                art,
                cax=f.add_axes([0.15, 0.128, 0.41, 0.028]),
                orientation="horizontal",
                ticks=np.arange(-10, 51, 10),
            )
            c.set_label("Conditional mean anomaly (mm)", labelpad=1.4)
        elif i == 2:
            c = f.colorbar(
                art,
                cax=f.add_axes([0.695, 0.128, 0.267, 0.028]),
                orientation="horizontal",
                ticks=np.arange(0, 51, 10),
            )
            c.set_label("MSE reduction (mm²)", labelpad=1.4)
        if i > 0:
            c.outline.set_visible(False)
            c.ax.tick_params(length=1.6, labelsize=8.2, pad=2)
    print("Field extent", p.min(), p.max(), d.max())
    finish(f, 1)


def architecture():
    f = frame(3.46)
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 100), ylim=(5, 54))
    a.axis("off")

    def txt(x, y, label, col=INK, size=8.3, bold=False, align="center"):
        a.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            size=size,
            color=col,
            weight="bold" if bold else "normal",
            linespacing=1.16,
            zorder=4,
        )

    def box(x, y, w, h, line, sub="", col=BLUE, fill="#EFF5FA"):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.95",
                ec=col,
                fc=fill,
                lw=0.83,
                zorder=2,
            )
        )
        txt(x + w / 2, y + h / 2 + (1.55 if sub else 0), line, col, 8.55, True)
        if sub:
            txt(x + w / 2, y + h / 2 - 1.56, sub, INK, 8.0)

    def route(*points, col=SLATE):
        a.plot(*np.array(points).T, color=col, lw=1.05, zorder=1)
        a.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=9.6,
                lw=1,
                shrinkA=0,
                shrinkB=0,
                color=col,
                zorder=3,
            )
        )

    def limb(y):
        return (
            dict(col=TEAL, fill="#EAF6F1") if y == 0 else dict(col=RUST, fill="#FFF3E9")
        )

    txt(1, 51.7, "(a)  Native field estimator", INK, 10, True, "left")
    txt(98.9, 51.7, "One backbone per fit", SLATE, 8.6, False, "right")
    box(1, 37.2, 19, 9.3, "GNSS histories", "337 hourly slots")
    box(24, 42.6, 22, 7.1, "Transformer", "Time + station attention")
    box(24, 33.9, 22, 7.1, "Graph 111", "Recurrent + messages")
    box(51, 37.2, 19, 9.3, "Spatial query", "64 neighbours")
    box(75, 37.2, 24, 9.3, "Native output", "Mean, level, covariance")
    for y in (46.15, 37.45):
        route((20, 41.85), (22, 41.85), (22, y), (24, y), col=BLUE)
        route((46, y), (48.5, y), (48.5, 41.85), (51, 41.85), col=BLUE)
    route((70, 41.85), (75, 41.85), col=BLUE)
    txt(60.5, 49.1, "Static target  +  lead", SLATE, 8.25)
    route((60.5, 48), (60.5, 46.5))
    a.plot([1, 99], [31.8, 31.8], lw=0.7, color=PALE)
    txt(1, 29.4, "(b)  Directional read", INK, 10, True, "left")
    txt(70, 29.4, "17 trainable coefficients", SLATE, 8.55, False, "right")
    box(1, 14, 19, 9.4, "Recent reports", "16 sites × 13 h", **limb(0))
    box(24, 19.5, 22, 7.2, "Opposing reads", r"$R_{+}$  and  $R_{-}$", **limb(0))
    box(24, 9.8, 22, 7.2, "Lag contrasts", "1, 3 and 6 h", **limb(1))
    box(51, 19.5, 19, 7.2, "Mean and gap", r"$E,\ D$", **limb(0))
    box(51, 9.8, 19, 7.2, "Gate  " + r"$g$", "3 shared weights", **limb(1))
    route(
        (10.5, 37.2),
        (10.5, 34),
        (0.36, 34),
        (0.36, 25.4),
        (10.5, 25.4),
        (10.5, 23.4),
        col=TEAL,
    )
    route((20, 18.7), (22, 18.7), (22, 23.1), (24, 23.1), col=TEAL)
    route((20, 18.7), (22, 18.7), (22, 13.4), (24, 13.4), col=RUST)
    route((46, 23.1), (51, 23.1), col=TEAL)
    route((46, 13.4), (51, 13.4), col=RUST)
    box(
        75,
        14,
        24,
        9.4,
        "Joint prediction",
        r"$\mu_0+\alpha_h(E-b)+\beta_h gD$",
        INK,
        "#F3F5F7",
    )
    route((70, 23.1), (72.5, 23.1), (72.5, 20.6), (75, 20.6), col=TEAL)
    route((70, 13.4), (72.5, 13.4), (72.5, 16.8), (75, 16.8), col=RUST)
    route((87, 37.2), (87, 23.4), col=BLUE)
    txt(90.1, 28.8, r"$\mu_0,\ b$", BLUE, 9)
    route((87, 14), (87, 8.9), col=INK)
    txt(87, 7.1, "ZWD at 0–6 h", INK, 9, True)
    txt(
        24,
        7.1,
        r"Signed  $A_d$       /       Unsigned  $|A_d|$",
        RUST,
        8.55,
        True,
        "left",
    )
    finish(f, 2)


def capacity():
    f = frame(2.65)
    head(f, 0.013, 0.944, "(a)  A joint direction cue")
    head(f, 0.399, 0.944, "(b)  Fraction of the full gain recovered")
    a = f.add_axes([0.114, 0.272, 0.21, 0.56])
    a.set(xlim=(0, 2), ylim=(0, 2), aspect="equal")
    for j in [0, 1]:
        for i in [0, 1]:
            same = i == 1 - j
            a.add_patch(
                Rectangle(
                    (i, j), 1, 1, fc=TEAL if same else "#F9E4D7", ec=WHITE, lw=1.5
                )
            )
            a.text(
                i + 0.5,
                j + 0.5,
                "Same" if same else "Opposite",
                ha="center",
                va="center",
                color=WHITE if same else RUST,
                weight="bold",
                size=8.8,
            )
    a.set(
        xticks=[0.5, 1.5],
        xticklabels=["−", "+"],
        yticks=[0.5, 1.5],
        yticklabels=["+", "−"],
        xlabel="First report",
        ylabel="Second report",
    )
    a.tick_params(length=0, labelsize=10.6)
    for sp in a.spines.values():
        sp.set_visible(False)
    r = (
        csv("capacity/risks")
        .query("mask=='complete' and axis=='along'")
        .set_index("read")
        .gain_mm2
    )
    names = ["positive_projection", "magnitude", "signed_projection", "two_channel"]
    titles = ["Positive sum", "Magnitudes", "Signed contrast", "Two moments"]
    gains = 100 * r[names] / r.posterior
    a = f.add_axes([0.568, 0.272, 0.362, 0.56])
    grid(a, "x")
    for y, (val, col) in enumerate(zip(gains, [SLATE, SLATE, BLUE, TEAL])):
        a.hlines(y, 0, val, color=col, lw=2.0)
        a.plot(val, y, "o", ms=5.7, color=col, clip_on=False)
        a.text(
            val + 4.1,
            y,
            f"{val:.1f}%" if val < 99 else "100%",
            va="center",
            color=col,
            weight="bold",
            size=8.7,
        )
    a.set(
        yticks=range(4),
        yticklabels=titles,
        ylim=(3.5, -0.5),
        xticks=[0, 25, 50, 75, 100],
        xlim=(0, 100),
        xlabel="Reduction in excess error (%)",
    )
    a.tick_params(axis="y", length=0, pad=6, colors=INK)
    a.spines["left"].set_visible(False)
    finish(f, 9)


if __name__ == "__main__":
    fields()
    architecture()
    capacity()
