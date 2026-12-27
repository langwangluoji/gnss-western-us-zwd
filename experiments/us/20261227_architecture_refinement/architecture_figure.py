"""Architecture plate. Schematic source positions, no observational labels."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/architecture_refinement/figures"
os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent / "mpl_cache"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

navy, blue, teal, rust, grey, grid = "#172E49", "#175C99", "#008275", "#B74B22", "#526A80", "#D4DFE7"
mpl.rcParams.update({"font.family":"Arial", "font.size":8, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.linewidth":.6, "axes.edgecolor":grey,
                     "text.color":navy, "axes.labelcolor":navy, "xtick.color":navy,
                     "ytick.color":navy, "pdf.fonttype":42, "svg.fonttype":"none",
                     "svg.hashsalt":"western", "mathtext.fontset":"dejavusans"})


def save(fig, name):
    OUT.mkdir(exist_ok=True, parents=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=480, facecolor="white")
    fig.savefig(OUT / f"{name}_proof.png", dpi=160)
    plt.close(fig)


def plate():
    fig = plt.figure(figsize=(6.7, 4.86))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 670), ylim=(0, 486))
    ax.set_axis_off()

    def label(x, y, text, size=7.5, color=navy, bold=False, align="center"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal")

    def title(x, y, key, text):
        label(x, y, key, 10, blue, True, "left")
        label(x+19, y, text, 9, navy, True, "left")

    def box(x, y, w, name, sub, border=grey):
        ax.add_patch(FancyBboxPatch((x, y-24), w, 48, boxstyle="round,pad=0,rounding_size=4",
                                    lw=.8, edgecolor=border, facecolor="white"))
        label(x+w/2, y+8, name, 7.6, border, True)
        label(x+w/2, y-9, sub, 7, navy)

    def arrow(x, y, x1, y1, color=grey):
        ax.add_patch(FancyArrowPatch((x,y), (x1,y1), arrowstyle="-|>", mutation_scale=8,
                                     linewidth=.9, color=color, shrinkA=0, shrinkB=0))

    title(9, 470, "a", "Two shared passes for the reference graph")
    label(655, 469, "336 h per pass  ·  337 h in total", 7.3, grey, align="right")
    for x,w,name,sub,c in [(10,117,"Reference histories","ZWD and masks",grey),
                            (151,128,"Station encoder","Patches + 7 frames",blue),
                            (303,108,"Query read","≤64 codes, 8 heads",teal),
                            (435,103,"Decoder","Mean and scale",blue),
                            (562,98,"Joint update","0 to 6 h",navy)]:
        box(x, 416, w, name, sub, c)
        if x > 10:
            arrow(x-24,416,x,416)
    label(215, 452, "16-neighbour messages", 7, blue)
    label(357, 452, "Static query",7,teal)
    arrow(357, 444, 357, 440, teal)
    label(611, 452, "Innovations", 7, navy)
    for yy in [375, 179]:
        ax.plot([10,660], [yy,yy], lw=.65, c=grid)
    ax.plot([335,335], [194,360], lw=.65, c=grid)

    title(9, 355, "b", "Bearing bias in the second read")
    title(349, 355, "c", "Same-hour residual in the decoder")
    angle = np.deg2rad([4, 23, 44, 76, 155, 248, 344, 317])
    rad = np.array([39, 59, 29, 46, 52, 48, 51, 33])
    points = np.stack([np.cos(angle),np.sin(angle)],1) * rad[:,None]
    for x in [79, 418]:
        y = 277
        for r in [28, 59]:
            ax.add_patch(Circle((x,y), r, ec=grid, fill=False, lw=.8, ls="--"))
        for j, (dx,dy) in enumerate(points):
            c = (rust if j in [0,1,2,6] else blue) if x==79 else (teal if rad[j]<42 else blue)
            if x==418 and j in [1,5]:
                ax.scatter(x+dx,y+dy, s=18,c=grey,marker="x",lw=1)
                continue
            ax.plot([x,x+dx],[y,y+dy], c=c, alpha=.62, lw=.9)
            ax.scatter(x+dx,y+dy,s=22,c=c,zorder=3,edgecolors="white",linewidths=.4)
        ax.scatter(x,y,s=27,c=navy,marker="D",zorder=5,edgecolors="white",linewidths=.5)
    for x, body in [(154, [("Keep all candidates",navy),("Compare each bearing",grey),
                           ("with the other stations",grey),("Fixed or learned gain",rust)]),
                    (493, [("Keep current reports",navy),("Lift to query height",grey),
                           ("Compare 25 and 140 km",grey),("Gate the local contrast",teal)])]:
        for j,(line,c) in enumerate(body):
            label(x, 319-18*j, line, 7.6,c,j in (0,3),"left")
    label(154, 236, r"$s'_j=s_j-a\,u_j^\top\sum_{l\ne j}w_l u_l$", 8.1, navy, align="left")
    label(493, 236, r"$\Delta m_k=D\,g_k\,(z_N-z_W)$", 8.2, navy, align="left")
    label(10, 201, "Diamond, query      Orange, similar bearings (schematic)",7,grey,align="left")
    label(351, 201, "Cross, missing report      D, total variation between kernels",7,grey,align="left")
    title(9, 158, "d", "One additional hour of observations")
    label(655, 158, "Aligned verification times, t to t + 5 h",7.3,grey,align="right")
    label(152, 132, "Before the report",7.4,grey,True)
    label(476, 132, "After the report",7.4,grey,True)
    ax.plot([313,313],[8,141], c=grid, lw=1, ls="--")
    for y, name, left, right, out, c in [
        (106,"Full rerun","Previous trajectory","Encode both windows","Rerun mean",grey),
        (68,"Exact cache","Pre-injection state","Encode one window","Same mean",blue),
        (30,"Learned gain","Prior and factors","Update from innovations","Updated mean",teal)]:
        label(10,y,name,7.6,c,True,"left")
        label(207,y,left,7.6,navy)
        arrow(284,y,342,y,c)
        label(428,y,right,7.6,c,True)
        arrow(514,y,547,y,c)
        label(607,y,out,7.6,navy)
    save(fig, "architecture")


if __name__ == "__main__":
    plate()
