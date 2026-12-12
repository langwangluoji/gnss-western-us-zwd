"""Make the four-panel review figure from the published tables."""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

root = Path('experiments/us/20261212_frozen_four')
arrival, pair, risk = [pd.read_csv(root/(name+'.csv')) for name in ('arrival','contrasts','risk')]
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False})
fig, axs = plt.subplots(2,2,figsize=(12,8))
blue,green,red = '#435F88','#008673','#B4562A'
fig.subplots_adjust(left=.075,right=.96,bottom=.105,top=.85,hspace=.47,wspace=.24)
fig.text(.075,.936,'纯 GNSS 湿延迟场   /   方向、空间相关与强变化风险',fontsize=18,weight='bold')
fig.text(.075,.893,'2020 年美国西部   ·   20% 站网   ·   3 布局 × 2 种子等权   ·   1,463 个起报窗口   ·   预测时长 6 小时',color=blue)
for ax in axs.flat:
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.18)


def bars(ax, labels, series):
    for j,(values,name,color) in enumerate(series):
        x = np.arange(len(labels))+(j-.5)*.36
        b = ax.bar(x,values,.34,color=color,label=name)
        ax.bar_label(b,fmt='%.2f',padding=2,fontsize=9)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,ax.get_ylim()[1]*1.32)
    ax.legend(frameon=False,ncol=2,loc='upper left')


a = arrival.groupby('model')[['rate','hit45']].mean()*100
bars(axs[0,0],['可判方向','角差 ≤45°'],[(a.loc['tree'],'XGBoost-ZWD',blue),(a.loc['hybrid'],'Hybrid',green)])
axs[0,0].set_title('A    占全部三站事件的比例（%）',loc='left')
bands = ['0-50','50-150','150-300','300+']
for ax,test,col,title in [(axs[0,1],'F6','zstd','B    F6 站差标准化残差的标准差'),
                          (axs[1,0],'double','crps','C    站差变化 CRPS（mm，越低越好）')]:
    df = pair[pair.test==test].groupby(['model','band'])[col].mean()
    bars(ax,[b+' km' for b in bands],[(df.loc[m].loc[bands],n,c) for m,n,c in
                                     [('diagonal','独立高斯',blue),('rank64','Rank-64',green)]])
    ax.set_title(title,loc='left')
    if test=='F6':
        ax.axhline(1,color=red,ls='--',lw=1)
ax = axs[1,1]
vals = risk.groupby('event').coverage.mean().loc[['stable','moderate','wet','dry']]*100
b = ax.bar(['平稳','中等变化','强增湿','强减湿'],vals,color=[blue,blue,red,red],width=.55)
ax.bar_label(b,fmt='%.1f',padding=2)
ax.axhline(90,color=green,ls='--',lw=1)
ax.set_ylim(0,112)
ax.set_title('D    Hybrid F6 名义 90% 区间覆盖率（%）',loc='left')
fig.text(.075,.035,'A 含未检出事件。B、C 固定 Hybrid 均值和边际。D 按实测 6 小时变化事后分组，强变化绝对值 >15 mm。虚线为校准目标。',color=blue)
fig.savefig(root/'four.png',dpi=150)
