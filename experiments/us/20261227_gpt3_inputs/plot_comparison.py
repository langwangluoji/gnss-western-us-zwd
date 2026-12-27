"""Draw the paired GPT3 development comparisons from published aggregate tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/gpt3_inputs"
INK, SUB, GREEN, RED, GRID = "#162e41", "#496074", "#007875", "#a74821", "#d9e3e9"


def architecture():
    """One row per fitted network. Symbols in this panel use millimetres."""
    fig, ax = plt.subplots(figsize=(12.4,6.25), facecolor="white")
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1240),ylim=(0,625))
    ax.axis("off")
    t = ax.text
    t(67,569,"GPT3 如何参与稀疏站网的湿延迟估计",weight="bold",size=20)
    t(67,529,"同一个季节背景 B，分别用于补充输入和定义残差。两套网络独立训练，输出当前及未来 1–6 小时的 ZWD。",color=SUB)
    ax.plot([67,1180],[507]*2,color=GRID,lw=1)
    xs = (67,361,655,949)
    for x, title in zip(xs,("参考站历史","站点编码与消息传递","目标位置查询","输出与监督")):
        t(x+115,469,title,color=SUB,ha="center",size=11)
    def lane(y,color,bg,label,note,items):
        t(67,y+127,label,color=color,weight="bold",size=13)
        t(361,y+127,note,color=SUB,size=11)
        for j,(x,(head,formula,foot)) in enumerate(zip(xs,items)):
            ax.add_patch(Rectangle((x,y),230,106,fc=bg,ec="none"))
            t(x+115,y+76,head,ha="center",weight="bold",size=11)
            t(x+115,y+44,formula,ha="center",color=color,size=13)
            t(x+115,y+15,foot,ha="center",color=SUB,size=10)
            if j<3:
                ax.annotate("",(x+287,y+53),(x+236,y+53),
                            arrowprops={"arrowstyle":"-|>","color":color,"lw":1.5})
    lane(263,GREEN,"#ebf6f3","A    GPT3 作为输入特征","新增 1,600 个参数，网络学习如何结合观测与背景。",[
        ("观测与背景分别输入",r"$[Z_j(u),\ B_j(u)]$","按有效观测掩码对齐"),
        ("加入历史块和最近七帧",r"$W x + U c + b$","背景列与观测共同编码"),
        ("加入目标处的背景",r"$B_q(t),\ B_q(t+k)$","起报和逐时效查询共享投影"),
        ("直接估计湿延迟",r"$\widehat{Z}_q(t+k)$","监督量为目标处实测值")])
    lane(76,RED,"#fdf2eb","B    GPT3 作为残差背景","保留原参数量，模型学习偏离当地季节常态的部分。",[
        ("逐站逐时扣除背景",r"$r_j(u)=Z_j(u)-B_j(u)$","337 小时参考站历史"),
        ("传播带符号的残差",r"$L_{qj}\,r_j$","高程修正保持零残差"),
        ("预测目标处的残差",r"$\widehat{r}_q(t+k)$","监督量为实测值减背景"),
        ("按有效日期加回背景",r"$B_q(t+k)+\widehat{r}_q(t+k)$","加回系数固定为 1")])
    ax.plot([67,1180],[54]*2,color=GRID,lw=1)
    t(67,22,"j 为参考站，q 为目标位置，u 为历史时刻，t 为起报时刻，k 为时效。c 表示标准化背景，L 为高程因子。两路均不输入目标站实测。",color=SUB,size=10)
    return fig


def plot(font):
    mpl.rcParams.update({"font.family":font, "text.color":INK, "axes.labelcolor":SUB,
        "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False,
        "axes.spines.left":False, "axes.edgecolor":GRID, "font.size":11,
        "xtick.color":SUB, "ytick.color":SUB, "pdf.fonttype":42})
    frame = pd.read_csv(HERE/"paired/means.csv",dtype={"model":str}).query("density==20").set_index("model")
    ci = pd.read_csv(HERE/"paired/ci.csv").query("sampling=='two_way'").set_index(["name","endpoint"])
    names = [("feature","输入特征",GREEN),("residual","残差学习",RED)]
    fig = plt.figure(figsize=(12.4,6.25), facecolor="white")
    fig.text(.054,.91,"GPT3 作为输入特征与残差背景的配对试验",weight="bold",size=20)
    fig.text(.054,.85,"2019 年开发集    /    182 个计划参考站    /    211 个有效站代码    /    180 次起报    /    单位为 mm",
             color=SUB, size=11)
    fig.add_artist(Line2D([.054,.952],[.81,.81],transform=fig.transFigure,color=GRID,lw=1))
    fig.text(.054,.741,"A    相对原图的站均 RMSE 变化",weight="bold",size=13)
    fig.text(.537,.741,"B    误差变化的 95% 配对区间",weight="bold",size=13)
    a = fig.add_axes([.091,.249,.357,.372])
    a.set_axisbelow(True)
    a.grid(axis="y",color=GRID,lw=.7)
    a.axhline(0,color=INK,lw=1)
    b = fig.add_axes([.636,.249,.297,.393])
    b.axvline(0,color=INK,lw=1)
    cols = ["now",*[f"h{k}" for k in range(1,7)]]
    bounds = [0]
    for i,(tag,label,c) in enumerate(names):
        diff = frame.loc[tag,cols]-frame.loc["111",cols]
        a.plot(range(7),diff,marker=["o","s"][i],color=c,lw=1.9,ms=5,label=label)
        for j,key in enumerate(["now","future"]):
            row = ci.loc[(tag+"-111",key)]
            lo,hi = (row.sim_lo,row.sim_hi) if key=="now" else (row.lo,row.hi)
            bounds += [lo,hi]
            y = 3-2*j-i
            b.plot([lo,hi],[y,y],color=c,lw=2)
            b.plot([lo,hi],[y,y],"|",ms=8,color=c)
            b.plot(row.estimate,y,marker=["o","s"][i],color=c,ms=6)
            b.text(row.estimate,y+.175,f"{row.estimate:+.3f}",color=c,weight="bold",
                   ha="center",size=10,bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    a.legend(loc="lower left",bbox_to_anchor=(-.05,1.027),ncol=2,frameon=False,borderaxespad=0)
    a.set_xticks(range(7))
    a.set_xlabel("预测时效（小时）",labelpad=7)
    a.margins(y=.15)
    b.set_yticks([3,2,1,0],["当前 · 输入","当前 · 残差","1–6 h · 输入","1–6 h · 残差"])
    b.axhline(1.5,color=GRID,lw=.7)
    pad = .1 * np.ptp(bounds)
    b.set(xlim=(min(bounds)-pad,max(bounds)+pad), ylim=(-.5,3.63))
    b.set_xlabel("误差差值（负值表示改善）",labelpad=7)
    b.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    for ax in (a,b):
        ax.tick_params(length=0,pad=7)
    fig.text(.537,.67,"当前时刻对两种方法同时校正，未来六小时均值为逐项区间",color=SUB,size=10)
    fig.text(.054,.062,"每个模型分开计算 3 套布局、2 个种子的站均误差，再等权平均。配对重抽样采用 14 天和 200 km 分块，共 4,096 次。",
             color=SUB,size=10)
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(OUT/("inputs_2019."+ext),dpi=180)
    diagram = architecture()
    with PdfPages(OUT/"gpt3_networks_2019.pdf") as pdf:
        pdf.savefig(diagram)
        pdf.savefig(fig)
    diagram.savefig(OUT/"architecture.png",dpi=180)
    plt.close(diagram)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--font",default="Microsoft YaHei")
    plot(p.parse_args().font)
