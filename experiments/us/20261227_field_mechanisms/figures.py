"""Publication panels from public tables. Run from the repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE=Path(__file__).resolve().parent
OUT=BASE.parents[2]/"artifacts/ground_field_v2/field_learning/mechanisms_20261227/figures"
navy="#172E49"; blue="#175C99"; sea="#008275"; clay="#B74B22"; slate="#526A80"; grid="#D9E1E8"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
 "font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
 "text.color":navy,"axes.edgecolor":slate,"axes.labelcolor":navy,"ytick.color":navy,"xtick.color":navy,
 "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":2.4,"ytick.major.size":2.4,
 "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"western"})

def save(f,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ["png","pdf","svg"]:
        f.savefig(OUT/(name+"."+ext),dpi=480,facecolor="white")
    f.savefig(OUT/(name+"_proof.png"),dpi=150)
    plt.close(f)

def label(f,x,y,l,s):
    f.text(x,y,l,fontsize=10.4,color=blue,weight="bold",va="baseline")
    f.text(x+.028,y,s,fontsize=9.1,weight="bold",va="baseline")

def dot(ax,y,m,lo,hi,c,mark="o"):
    ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],color=c,fmt=mark,ms=4.2,elinewidth=1.2,capsize=2,capthick=.8,zorder=4)

def geometry():
    f=plt.figure(figsize=(6.65,3.84))
    label(f,.01,.947,"a","A fixed budget of 64 reports")
    # Schematic pairs. The matched radial design operates on 15 pairs in the study.
    angle=np.deg2rad([12,43,166,332,205,85,227,305,140,8,260,29,110])
    radii=np.array([.28,.46,.49,.56,.60,.68,.71,.76,.79,.86,.89,.94,.97])
    xy=np.stack([np.cos(angle),np.sin(angle)],1)
    for j,name in enumerate(["Aligned","Balanced"]):
        ax=f.add_axes([.022+j*.216,.585,.197,.318],aspect="equal",xlim=(-1.1,1.1),ylim=(-1.1,1.1))
        ax.axis("off")
        for r in [.5,1.]:
            ax.add_patch(plt.Circle((0,0),r,ec=grid,fc="none",lw=.65))
        chosen=[0]
        for i in range(1,len(xy),2):
            v=xy[i:i+2]@(xy[0] if j==0 else xy[chosen].sum(0))
            chosen.append(i+int(v.argmax() if j==0 else v.argmin()))
        col=clay if not j else sea
        pos=xy*radii[:,None]
        for i,(x,y) in enumerate(pos):
            if i in chosen:
                ax.plot([0,x],[0,y],color=col,lw=.7,alpha=.77)
            ax.scatter(x,y,s=20 if i in chosen else 13,marker="o" if i else "D",
                       c=(col if i else navy) if i in chosen else "white",
                       edgecolor=(col if i else navy) if i in chosen else "#94A7B7",lw=.65,zorder=4)
        ax.scatter(0,0,marker="+",color=navy,linewidths=1.5,s=44,zorder=6)
        f.text(.120+j*.216,.548,name,color=col,weight="bold",ha="center")
    label(f,.493,.947,"b","Error from changing the selection rule")
    ax=f.add_axes([.716,.605,.262,.29])
    ax.axvline(0,c=slate,lw=.8); ax.axhline(1.5,c=grid,lw=.7)
    marker=[clay,slate,sea,sea]
    for t,(name,key) in enumerate([("mask","aligned-random"),("mask","height-random"),("bearing","balance-coin"),("bearing","balance-nearest")]):
        r=pd.read_csv(BASE/f"support/{name}_effects.csv").set_index("name").loc[key]
        dot(ax,3-t,r.estimate,r.sim_lo,r.sim_hi,marker[t],"o" if t<2 else "s")
    ax.set_ylim(-.55,3.55);ax.set_xlim(-.35,.83);ax.set_xticks([-.25,0,.25,.5,.75],["−.25","0",".25",".50",".75"])
    ax.set_yticks([3,2,1,0],["Aligned − random","Height − random","Balanced − random","Balanced − nearest"])
    ax.tick_params(axis="y",length=0);ax.spines["left"].set_visible(False)
    ax.set_xlabel("Δ RMSE (mm)",labelpad=2)
    label(f,.01,.426,"c","Error reduction by graph frequency")
    ax=f.add_axes([.103,.114,.333,.255]);ax.axvline(0,c=slate,lw=.7)
    s=pd.read_csv(BASE/"spectrum/bands.csv").query("scale_km==100 and center=='raw'")
    for h,col,marker,y in [(0,blue,"o",.13),(6,sea,"s",-.13)]:
        for j,b in enumerate(["constant","low","middle","high"]):
            r=s[(s.lead==h)&(s.band==b)].iloc[0]
            dot(ax,3-j+y,r.gain,r.sim_lo,r.sim_hi,col,marker)
    ax.set_ylim(-.5,3.5); ax.set_xlim(-1.6,14);ax.set_xticks([0,4,8,12])
    ax.set_yticks([3,2,1,0],["Mean","Low","Middle","High"]);ax.set_xlabel("Attention − graph MSE (mm²)")
    ax.legend([Line2D([],[],color=c,marker=m,ms=4,lw=0) for c,m in [(blue,"o"),(sea,"s")]],["0 h","6 h"],
              frameon=False,ncol=2,loc="lower right",handlelength=.8,columnspacing=.9,handletextpad=.25,borderpad=.1,fontsize=7.6)
    label(f,.493,.426,"d","Within-month spatial variation")
    ax=f.add_axes([.582,.114,.39,.255]);ax.set_xlim(-.2,4.2);ax.set_ylim(0,100)
    v=pd.read_csv(BASE/"spatial/increments.csv").query("height=='all' and scale=='centred' and not (lo==25 and hi==150)")
    for h,col,m in [(0,blue,"o"),(6,sea,"s")]:
        y=v[v.h==h].sort_values("lo").semivariance_ratio.to_numpy()*100
        assert len(y)==5
        ax.plot(np.arange(5),y,c=col,marker=m,ms=4,lw=1.3)
    ax.set_yticks([0,25,50,75,100]);ax.set_ylabel("Retained (%)",labelpad=2.5)
    ax.set_xticks(range(5),["≤25","25–75","75–150","150–350",">350"])
    ax.tick_params(axis="x",labelsize=7.3)
    ax.set_xlabel("Separation of verification sites (km)")
    ax.grid(axis="y",color=grid,lw=.45);ax.set_axisbelow(True)
    ax.text(.02,.87,"0 h",color=blue,transform=ax.transAxes,weight="bold")
    ax.text(.17,.87,"6 h",color=sea,transform=ax.transAxes,weight="bold")
    save(f,"Fig11")

def update():
    f=plt.figure(figsize=(6.65,2.37))
    label(f,.01,.926,"a","Value of additional reference reports")
    ax=f.add_axes([.093,.198,.36,.580]);ax.set_ylabel("Reduction (mm²)")
    s=pd.read_csv(BASE/"updates/update_value.csv").query("policy=='random' and lead==0")
    for key,col,m,dx in [("drop",blue,"o",-.075),("gain",clay,"s",.075)]:
        a=s[s.name==key].set_index("stratum").loc[["below05","05to25","25plus"]]
        ax.errorbar(np.arange(3)+dx,a.estimate,yerr=[a.estimate-a.lo,a.hi-a.estimate],c=col,fmt=m,capsize=2,lw=1.15,ms=4)
    ax.set_xlim(-.4,2.4);ax.set_ylim(-5,245);ax.set_yticks([0,50,100,150,200])
    ax.set_xticks(range(3),["<5%","5–25%","≥25%"]);ax.set_xlabel("Predicted share of variance removed")
    ax.legend(["Predicted variance","Observed MSE"],loc="upper left",frameon=False,borderpad=.05,handlelength=.9,fontsize=7.7)
    label(f,.506,.926,"b","Persistence of the initial anomaly")
    ax=f.add_axes([.582,.198,.393,.58])
    s=pd.read_csv(BASE/"horizon/memory.csv").query("region=='original' and center=='year'")
    for key,col,ls in [("network",blue,"-"),("contrast",sea,"--")]:
        a=s[s.part==key].sort_values("lead")
        ax.plot(a.lead,a.memory,ls=ls,c=col,lw=1.4)
    ax.set_xscale("log");ax.set_xlim(1,90);ax.axhline(0,color=slate,lw=.65,zorder=0)
    ax.set_xticks([1,3,7,14,30,90],["1","3","7","14","30","90"])
    ax.set_ylim(-.11,.92);ax.set_yticks([0,.2,.4,.6,.8]);ax.set_ylabel("Correlation")
    ax.set_xlabel("Days from issue (log scale)")
    ax.legend(["Network mean","Spatial contrasts"],frameon=False,loc="upper right",borderpad=.05,handlelength=1.65,fontsize=7.7)
    save(f,"FigS13")

if __name__=="__main__":
    geometry()
    update()
