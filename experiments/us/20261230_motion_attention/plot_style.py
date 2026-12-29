"""Consistent print sizes for double-column publication figures. Python + matplotlib."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa:E402

HERE = Path(__file__).resolve().parent
OUTPUT = (
    HERE.parents[2] / "artifacts/ground_field_v2/ZWD_2026-12-30_运动辨识与连续场注意力"
)
FOLDER = OUTPUT / "figures"
TEAL = "#00756A"
BLUE = "#215B9A"
RUST = "#B44922"
PLUM = "#75549D"
INK = "#142E42"
SLATE = "#466275"
PALE = "#D5E1E6"
WHITE = "#FFFFFF"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.7,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "axes.labelsize": 8.7,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.edgecolor": "#78909E",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "legend.fontsize": 8.2,
        "svg.fonttype": "none",
        "svg.hashsalt": "motion-attention",
        "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans",
        "xtick.major.pad": 3.2,
        "ytick.major.pad": 3.2,
    }
)


def frame(height):
    return plt.figure(figsize=(7.16, height))


def head(fig, x, y, title):
    fig.text(x, y, title, ha="left", va="center", weight="bold", size=9.7)


def grid(a, axis="y"):
    a.grid(axis=axis, color=PALE, lw=0.54)
    a.set_axisbelow(True)


def csv(key):
    return pd.read_csv(HERE / (key + ".csv"), float_precision="round_trip")


def finish(f, i):
    FOLDER.mkdir(parents=True, exist_ok=True)
    folder = OUTPUT / "revision" / "qa"
    folder.mkdir(parents=True, exist_ok=True)
    f.canvas.draw()
    for t in f.findobj(mpl.text.Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        box = t.get_window_extent().transformed(f.transFigure.inverted())
        if box.width and (min(box.x0, box.y0) < -0.008 or max(box.x1, box.y1) > 1.008):
            raise ValueError(f"Figure {i} boundary: {t.get_text()} {box}")
    for ext in ("pdf", "svg", "png"):
        f.savefig(FOLDER / f"Fig{i:02}.{ext}", dpi=500)
    f.savefig(folder / f"Fig{i:02}.png", dpi=160)
    plt.close(f)
