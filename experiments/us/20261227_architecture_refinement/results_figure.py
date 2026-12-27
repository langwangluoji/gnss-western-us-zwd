"""Rebuild development figures from the published aggregate tables."""
from architecture_figure import HERE, save, plt, np, navy, blue, teal, rust, grey, grid
import pandas as pd

A = ["bearing", "fixed_bearing", "range_control"]
B = ["local_delta", "local_plain"]
NAMES = dict(zip(A+B, ["Learned bearing", "Fixed bearing", "Distance", "Local contrast", "Kernel mean"]))
COLORS = dict(zip(A+B, [blue, rust, grey, teal, grey]))


def read(phase, tab):
    return pd.read_csv(HERE / ("results_" + phase) / (tab + ".csv"))


def setup(ax, title, axis="x"):
    ax.set_title(title, weight="bold", fontsize=8.7, loc="left", pad=9)
    ax.tick_params(length=2, labelsize=7.5)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=grid, linewidth=.5)


def effect(ax, df, tags, title, limit, unit, bounds):
    setup(ax, title)
    ax.axvline(0, color=navy, lw=.8)
    ax.axvline(limit, color=rust, ls="--", lw=.85)
    ax.set_xlim(*bounds)
    ax.set_ylim(-.6, len(tags)-.15)
    ax.set_yticks(range(len(tags)), [NAMES[m] for m in reversed(tags)])
    for i, tag in enumerate(reversed(tags)):
        r = df.set_index("name").loc[tag+"-111"]
        x = np.array([r.sim_lo, r.estimate, r.sim_hi])
        if unit == "%":
            x *= r.change_pct/r.estimate
        ax.errorbar(x[1], i, xerr=np.abs(x[[0,2]]-x[1])[:, None], color=COLORS[tag],
                    fmt="o", markersize=4.7, capsize=3, lw=1.35, markeredgecolor="white", mew=.7)
    ax.set_xlabel("Change in RMSE ("+unit+")")


def spatial():
    fig = plt.figure(figsize=(6.85, 5.08))
    left = [.154,.657,.321,.245]
    right = [.642,.657,.32,.245]
    effect(fig.add_axes(left),read("A","ci").query("sampling=='two_way' and endpoint=='now' and density==20"),
           A,"a   Current ZWD at withheld sites",-.10,"mm",(-.112,.046))
    effect(fig.add_axes(right), read("B","contrast_intervals"),B,
           "b   Within-month differences, ≤25 km",-2,"%",(-2.24,.62))
    fig.text(.55,.532,"Points, paired estimates     Bars, simultaneous 95% intervals     Dashed lines, required reduction",
             fontsize=7.4, ha="center", color=grey)
    ax = fig.add_axes([.154,.158,.321,.275])
    setup(ax,"c   Coverage stress tests")
    ax.axvline(0, lw=.8, color=navy)
    s = read("A","strata").query("group=='one_sided' and bin==1 and density==20").groupby("model").macro.mean()
    h = read("A","hole_means").query("mask=='hole'").set_index("model").now
    for j,(v,marker,label,c) in enumerate([(s,"o","One-sided",blue),(h,"^","Hole",rust)]):
        ax.scatter([v[tag]-v["111"] for tag in A[::-1]],np.arange(3)+.18-.36*j, s=25,label=label,
                   marker=marker, color=c, edgecolor="white",linewidth=.6,zorder=3)
    ax.set_xlim(-.085,.033)
    ax.set_ylim(-.58,3.1)
    ax.set_yticks(range(3), [NAMES[m] for m in A[::-1]])
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=7.3,columnspacing=1.3,handletextpad=.2,borderaxespad=0)
    ax.set_xlabel("Change in site RMSE (mm)")
    ax = fig.add_axes([.642,.158,.32,.275])
    setup(ax,"d   Error by station separation","y")
    d = read("B","contrast_pairs").query("scale=='centred' and seed==0")
    ax.axhline(0,lw=.8,color=navy)
    for j,tag in enumerate(B):
        v = d[d.model==tag].sort_values("hi")
        ax.bar(np.arange(3)-.18+.36*j,v.delta,width=.33,label=NAMES[tag],color=COLORS[tag])
    ax.set_ylim(-.015,.012)
    ax.set_xticks(range(3),["0–25","25–75","75–150"])
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=7.1,columnspacing=.8,handletextpad=.35,
              handlelength=1.1,borderaxespad=0)
    ax.set_xlabel("Separation (km)")
    ax.set_ylabel("Change in pair RMSE (mm)")
    fig.text(.55,.025,"All changes are relative to the original graph. Negative values favour the alternative.",
             fontsize=7.4, ha="center",color=grey)
    save(fig,"spatial")


def correlation():
    fig, axes = plt.subplots(1,2,figsize=(6.85,2.93))
    fig.subplots_adjust(left=.09, right=.977, bottom=.235, top=.87, wspace=.26)
    df = read("E","dependence")
    for i,ax in enumerate(axes):
        setup(ax,["a   Observed delay and forecast error","b   Error by height difference"][i],"y")
        ax.set_ylim(-.08,1.045)
        ax.set_xlim(-.15,4.15)
        ax.axhline(0,color=navy,lw=.6)
        ax.set_xticks(range(5),["0–25","25–75","75–150","150–250","250–500"],fontsize=6.9)
        ax.set_xlabel("Station separation (km)")
        if i==0:
            ax.set_ylabel("Mean within-month correlation")
            lines = [(0,"all","observed",navy,"Observed, 0 h","o"),
                     (0,"all","error",blue,"Error, 0 h","s"),(6,"all","error",rust,"Error, 6 h","^")]
        else:
            lines = [(h,a,"error",c,f"{h} h, {text}",mark) for h,c in [(0,blue),(6,rust)]
                     for a,text,mark in [("lt500","<500 m","o"),("ge500","≥500 m","^")]]
        for h,a,field,c,label,m in lines:
            v = df[(df.lead==h)&(df.height==a)].sort_values("hi")
            ax.plot(range(5),v[field],lw=1.2,marker=m,ms=4.5,ls="--" if a=="ge500" else "-",
                    label=label,color=c,mfc="white" if a=="ge500" else c)
        ax.legend(frameon=True,framealpha=1,edgecolor="none",borderpad=.15,
                  loc="lower left" if i==0 else "upper right",bbox_to_anchor=(0,.038) if i==0 else (1,1),
                  fontsize=7.1,handlelength=1.8,borderaxespad=.1,labelspacing=.28)
    fig.text(.52,.025,"Station pairs per bin, from left to right    "+
             "    ·    ".join(f"{n:,}" for n in df.query("lead==0 and height=='all'").pairs),
             ha="center",fontsize=7.3,color=grey)
    save(fig,"correlation")


def update():
    fig = plt.figure(figsize=(6.85,3.3))
    ax = fig.add_axes([.094,.29,.37,.58])
    setup(ax,"a   Error after the report arrives","y")
    s = read("C","update_means").set_index("model")
    for tag,label,c,m in [("prior111","Old graph forecast",grey,"o"),
                          ("cov111","Graph conditioning",rust,"^"),
                          ("learned","Learned update",teal,"s"),
                          ("fresh","Full rerun",blue,"D")]:
        v = s.loc[tag,["now","h1","h2","h3","h4","h5"]]
        ax.plot(range(6),v,color=c,lw=1.15,marker=m,ms=4,markeredgecolor="white",mew=.4,label=label)
    ax.set_ylabel("Site RMSE (mm)")
    ax.set_xlabel("Hours since the report")
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.31),fontsize=7.15,
              labelspacing=.32,handletextpad=.4,borderpad=.15,columnspacing=.85)
    ax = fig.add_axes([.638,.29,.326,.58])
    setup(ax,"b   Time after the report arrives")
    cost = read("C","cost_update")
    order = ["learned","cov111","cached","fresh"]
    for j,seed in enumerate([17,42]):
        sample = cost[cost.seed==seed].set_index("model").loc[order]
        med,high = sample.update_median_ms,sample.update_p90_ms
        y = np.arange(4)+.14-.28*j
        color = [blue,teal][j]
        ax.hlines(y,med,high,color=color,lw=1.2)
        ax.scatter(med,y,s=19,marker=["o","s"][j],color=color,label=f"Seed {seed}")
        ax.scatter(high,y,s=18,marker="|",color=color)
    ax.set_yticks(range(4),["Learned","Condition","Exact cache","Full rerun"])
    ax.set_ylim(-.52,3.57)
    ax.set_xlim(left=0)
    ax.set_xlabel("Online time (ms)")
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.31),
              borderpad=.15,fontsize=7.2,handletextpad=.2,columnspacing=.8)
    fig.text(.797,.036,"Symbols, median     Ticks, 90th percentile",ha="center",fontsize=7,color=grey)
    save(fig,"update")


def probability():
    s = read("E","uncertainty").set_index("name")
    keys = ["mean_h0","mean_h6","pair_0_25km_h0_h0","pair_0_25km_h6_h6","site_h0","site_h6"]
    fig,axes = plt.subplots(1,2,figsize=(6.85,3.21),sharey=True)
    fig.subplots_adjust(left=.184,right=.97,bottom=.26,top=.87,wspace=.17)
    for i,(ax,metric,title,xlabel) in enumerate(zip(axes,["cover90","width90"],
          ["a   Coverage of central 90% intervals","b   Interval width"],["Coverage (%)","Width (mm)"])):
        setup(ax,title)
        if not i:
            ax.axvline(90,lw=.95,ls="--",color=rust)
        for j,(tag,label,c,m) in enumerate([("sites","Independent sites",grey,"o"),("neural","Shared factors",blue,"s")]):
            v = s.loc[[k+"."+metric for k in keys],tag].values[::-1]*(1 if i else 100)
            y = np.arange(len(keys))+.135-.27*j
            ax.scatter(v,y,s=21,color=c,marker=m,label=label,zorder=3)
        ax.set_yticks(range(6),["Site, 6 h","Site, 0 h","Pair, 6 h","Pair, 0 h","Mean, 6 h","Mean, 0 h"])
        ax.set_ylim(-.48,5.5)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, None if i else 102)
        for yy in [1.5,3.5]:
            ax.axhline(yy,color=grid,lw=.6)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.54,.04),
               ncol=2,frameon=False,handletextpad=.25)
    fig.text(.545,.024,"Mean, reporting sites at each issue     Pair, difference over ≤25 km     Site, one marginal",
             ha="center",fontsize=7.1,color=grey)
    save(fig,"probability")


if __name__ == "__main__":
    spatial()
    correlation()
    update()
    probability()
