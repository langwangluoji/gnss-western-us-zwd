"""Sampling panels and GNSS cross-group alignment. Fig. 6 requires local site metadata."""

import json

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle

from world import HERE, layout
from plot_style import (
    BLUE,
    RUST,
    TEAL,
    INK,
    PALE,
    WHITE,
    csv,
    frame,
    finish,
    head,
)
from plot_control import forest


def geometry():
    # A local figure bundle can carry only the map and projected plot coordinates.
    portable = HERE / "figure_geometry.json"
    if portable.exists():
        geo = json.loads(portable.read_bytes())
        fit, dev = (pd.DataFrame(geo[k], columns=["x", "y"]) for k in ("fit", "dev"))
        assert len(fit) == 908 and len(dev) == 223
        return geo["atlas"], fit, dev
    root = HERE.parents[2] / "artifacts/ground_field_v2"
    atlas = json.loads((root / "field_learning/manuscript/atlas.json").read_bytes())
    split = pd.read_csv(root / "data_v1/split.csv")
    roster = json.loads((root / "tongji_v3/formal_01/contract.json").read_bytes())[
        "split"
    ]
    dev = split[split.role == "dev"]
    fit = split[split.role == "train"].iloc[roster["fit"]]
    assert len(fit) == 908 and len(dev) == 223
    assert fit.physical_group.nunique() == 891 and dev.physical_group.nunique() == 217
    assert not set(fit.physical_group) & set(dev.physical_group)
    return atlas, fit, dev


def network(ax):
    atlas, fit, dev = geometry()
    ax.set(xlim=(-780, 795), ylim=(-1060, 1410), aspect="equal", facecolor="#DEEDF6")
    for ring in atlas["land"]:
        ax.add_patch(Polygon(ring, fc="#FBFAF7", ec="none"))
    for kind, color in [("states", "#A3B5BD"), ("land", "#7190A2")]:
        ax.add_collection(LineCollection(atlas[kind], colors=color, lw=0.46))
    for t, color, m, scale in [(fit, BLUE, "o", 5.5), (dev, RUST, "^", 12.5)]:
        assert (
            t.x.between(-780000, 795000).all() and t.y.between(-1060000, 1410000).all()
        )
        ax.scatter(
            t.x / 1000,
            t.y / 1000,
            marker=m,
            s=scale,
            color=color,
            edgecolors=WHITE,
            lw=0.25,
            alpha=0.91,
        )
    lat = ["30", "35", "40", "45"]
    lon = ["-120", "-115"]
    ax.set_yticks(
        [np.interp(-780, *np.array(atlas["parallels"][k]).T) for k in lat],
        [k + "°N" for k in lat],
    )
    ax.set_xticks(
        [np.interp(-1060, *np.array(atlas["meridians"][k])[:, ::-1].T) for k in lon],
        [k[1:] + "°W" for k in lon],
    )
    ax.tick_params(pad=2.2, labelsize=8.2)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#A3B5BD")


def persistence():
    f = frame(3.59)
    head(f, 0.012, 0.949, "(a)  Western GNSS network")
    head(f, 0.418, 0.949, "(b)  Agreement across disjoint station groups")
    network(f.add_axes([0.057, 0.162, 0.305, 0.724]))
    f.text(0.016, 0.036, "●  908 training", color=BLUE, size=8.4, weight="bold")
    f.text(0.173, 0.036, "▲  223 development", color=RUST, size=8.4, weight="bold")
    a = f.add_axes([0.615, 0.161, 0.354, 0.63])
    values = (
        csv("persistence/observed")
        .query("transform=='bounded'")
        .set_index(["metric", "window"])
    )
    synthetic = (
        csv("persistence/control")
        .query("transform=='bounded'")
        .groupby(["law", "window"])
        .rho.mean()
    )
    labels = [
        "GNSS",
        "Rotated dates",
        "Still, exponential",
        "Still, Gaussian",
        "Moving",
    ]
    forest(a, labels, (-0.028, 0.79), [0, 0.2, 0.4, 0.6], "Normalized alignment")
    pos = np.arange(len(labels), dtype=float)
    pos[2:] += 0.36
    a.set(ylim=(4.93, -0.49), yticks=pos, yticklabels=labels)
    a.axhline(1.69, color=PALE, lw=0.8)
    for w, tag, col, m, dy in [
        ("concurrent", "Same window", BLUE, "o", -0.125),
        ("disjoint", "Earlier window", TEAL, "s", 0.125),
    ]:
        obs = values.xs(w, level="window").loc[["aligned", "rotated"]]
        ctrl = synthetic.xs(w, level="window").loc[
            ["stationary", "gaussian_time", "moving"]
        ]
        v = np.r_[obs.estimate.values, ctrl.values]
        a.errorbar(
            v[:2],
            pos[:2] + dy,
            xerr=np.stack([obs.estimate - obs.lo, obs.hi - obs.estimate]),
            fmt=m,
            color=col,
            elinewidth=1.35,
            capsize=3,
            ms=4.8,
        )
        a.plot(v[2:], pos[2:] + dy, m, color=col, ms=4.8, label=tag)
        for j, (x, y) in enumerate(zip(v, pos + dy)):
            xx = x + 0.031
            if j < 2:
                xx = obs.hi.iloc[j] + 0.02
            a.text(xx, y, f"{x:.3f}", ha="left", va="center", size=8.05, color=col)
    a.legend(
        loc="center",
        bbox_to_anchor=(0.265, 1.105),
        ncol=2,
        handletextpad=0.1,
        columnspacing=1.5,
    )
    finish(f, 6)


def sampling():
    f = frame(3.12)
    head(f, 0.014, 0.948, "(a)  Matched observation patterns")
    head(f, 0.517, 0.948, "(b)  Block minus spread")
    for j, kind in enumerate(("block", "spread")):
        g = layout(200, "open", kind)
        a = f.add_axes([0.097, 0.565 - j * 0.362, 0.346, 0.28])
        mask = g.mask
        for i, row in enumerate(mask):
            for h, valid in enumerate(row):
                a.add_patch(
                    Rectangle(
                        (h, i), 0.94, 0.91, fc=BLUE if valid else "#E4EBEF", ec="none"
                    )
                )
        a.set(
            xlim=(0, 13), ylim=(16, 0), yticks=[0.5, 7.5, 15.5], yticklabels=[1, 8, 16]
        )
        a.set_ylabel(
            "Block" if j == 0 else "Spread", color=INK, weight="bold", labelpad=3.2
        )
        if j == 0:
            a.set_xticks([])
        else:
            a.set_xticks([0.5, 3.5, 6.5, 9.5, 12.5], ["−12", "−9", "−6", "−3", "0"])
            a.set_xlabel("Report time (h)")
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
    src = (
        csv("sampling/risk")
        .query("contrast=='mask' and arm=='signed' and h==0 and output=='point'")
        .set_index(["backbone", "metric"])
    )
    a = f.add_axes([0.678, 0.20, 0.3, 0.65])
    forest(
        a,
        ["Bayes risk", "T excess", "T total", "Graph excess", "Graph total"],
        (-2.16, 1.89),
        [-2, -1, 0, 1],
        "MSE difference (mm²)",
    )
    a.axhline(0.5, lw=0.7, color=PALE)
    a.axhline(2.5, lw=0.7, color=PALE)
    for j, (key, k, c, marker) in enumerate(
        [
            ("attention", "posterior", RUST, "D"),
            ("attention", "excess", BLUE, "o"),
            ("attention", "risk", BLUE, "o"),
            ("111", "excess", TEAL, "s"),
            ("111", "risk", TEAL, "s"),
        ]
    ):
        row = src.loc[key, k]
        a.errorbar(
            row.effect,
            j,
            xerr=[[row.effect - row.lo], [row.hi - row.effect]],
            fmt=marker,
            ms=5.5,
            color=c,
            markerfacecolor=WHITE if k == "excess" else c,
            mew=1.25,
            elinewidth=1.45,
            capsize=3,
        )
        x = 0.28 if k == "excess" else -0.75 if k == "posterior" else 0.68
        a.text(
            x,
            j,
            f"{row.effect:+.2f}".replace("-", "−"),
            va="center",
            color=c,
            weight="bold",
            size=8.6,
        )
    finish(f, 11)


if __name__ == "__main__":
    persistence()
    sampling()
