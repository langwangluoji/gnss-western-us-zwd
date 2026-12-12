"""Plot paired effects; run after all route A evaluations finish."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

p=Path('experiments/us/20261212_route_a')
a=pd.read_csv(p/'attribution.csv')
d=pd.read_csv(p/'distance.csv')
s=pd.read_csv(p/'static_paired.csv')
bands=['0-50','50-150','150-300','300+']
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
fig,axes=plt.subplots(1,3,figsize=(15,4.8))
blue,green='#345C88','#008575'
ax=axes[0]
v=a[a.year==2020].groupby('band')[['space_gain','time_gain']].mean().loc[bands]
ax.bar(bands,v.space_gain,label='空间分摊',color=blue)
ax.bar(bands,v.time_gain,bottom=v.space_gain,label='时间分摊',color=green)
ax.set_title('A1   站差变化 CRPS 收益（mm）')
ax.set_xlabel('距离（km）')
ax=axes[1]
v=d[(d.year==2020)&(d.band=='0-50')].groupby(['alpha','contrast']).coverage.mean()
x=np.arange(3)
for i,(alpha,c,label) in enumerate([(0,blue,'原模型'),(.5,green,'距离校准')]):
    bars=ax.bar(x+(i-.5)*.34,v.loc[alpha].loc[['h0','F6','full']]*100-85,.34,bottom=85,color=c,label=label)
    ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
ax.axhline(90,ls='--',color='#A85229')
ax.set_ylim(85,104)
ax.set_xticks(x,['h0 站差','F6 站差','站差变化'])
ax.set_title('A2   近站 90% 区间覆盖率（%）')
ax=axes[2]
leads=['h'+str(i) for i in range(7)]
v=s[s.layout.str.endswith('0.2')].groupby(['year','arm'])[leads].mean()
for year,c in [(2019,blue),(2020,green)]:
    ax.plot(range(7),v.loc[year,'static']-v.loc[year,'dynamic'],marker='o',color=c,label=str(year))
ax.axhline(0,color='grey',lw=1)
ax.set_title('A4   静态减动态站宏 RMSE（mm）')
ax.set_xlabel('预报时效（小时）')
for ax in axes:
    ax.spines[['right','top']].set_visible(False)
    ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
    if ax!=axes[1]:
        ax.set_ylim(top=ax.get_ylim()[1]*1.3)
fig.subplots_adjust(left=.053,right=.98,bottom=.21,top=.86,wspace=.29)
fig.text(.053,.04,'纯 ZWD  /  20% 站网，三布局 × 双种子等权。A1、A2 为 2020 年，近站 <50 km。A4 为 2019 年开发面板与 2020 年每 6 小时起报，正值表示动态门控误差更低。')
fig.savefig(p/'effects.png',dpi=150)
