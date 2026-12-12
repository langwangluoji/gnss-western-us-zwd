from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root = Path('experiments/us/20261212_gnss_field_diagnostics')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
fig, ax = plt.subplots(1, 2, figsize=(12,4.6))
colors = ['#35578C','#078574']
e = pd.read_csv(root/'events.csv').query("density==20 and year==2020 and event!='all'")
p = pd.read_csv(root/'pairs.csv').query('density==20 and lead==6')
for i, model in enumerate(['xgb_zwd','v24_hybrid']):
    v = e[e.model==model].groupby('event').direction.mean()
    bars = ax[0].bar(np.arange(2)+(i-.5)*.36,v[['wet','dry']]*100,.36,color=colors[i],
                     label=['XGBoost-ZWD','Hybrid'][i])
    ax[0].bar_label(bars,fmt='%.1f',padding=2)
ax[0].set(xticks=[0,1],xticklabels=['强增湿','强减湿'],ylim=(0,100),title='2020 年  |  6 小时变化方向正确率（%）')
bands = ['0-10','10-25','25-50','50-150','150-300','300-inf']
for i, year in enumerate([2019,2020]):
    v = p[p.year==year].groupby('band')[['rank64','diagonal']].mean().loc[bands]
    ax[1].plot(range(6),100*(1-v.rank64/v.diagonal),['s--','o-'][i],color=colors[i],label=str(year),lw=2)
ax[1].set(xticks=range(6),xticklabels=bands[:-1]+['≥300'],title='Hybrid  |  F6 站差 CRPS 降幅（%）',xlabel='站间距离（km）')
for a in ax:
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.18)
    a.legend(frameon=False,ncol=2,loc='upper right')
fig.subplots_adjust(bottom=.25,top=.86,wspace=.22)
fig.text(.06,.04,'纯 ZWD   /   20% 站网，3 布局 × 2 种子等权   /   强变化 >15 mm（绝对值）   /   Rank-64 对同边际独立高斯，首档仅 7、5 对站',fontsize=10)
fig.savefig(root/'diagnostics.png',dpi=155)
