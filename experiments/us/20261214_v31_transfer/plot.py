"""Plot and cross-check the 2019 transfer experiment from its published CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(root/(name+'.csv'))

s=read('scores')
assert len(s)==3*2*7*(3*5+2) and np.isfinite(s.crps).all()
assert s.coverage.between(0,1).all() and (s.width>0).all()
assert len(read('probe'))==72
x=s.query('density==0.2').groupby(['radius','model','h']).crps.mean()
fixed=read('fixed').groupby(['radius','model','h']).crps.mean()
for r in (10,50):
    np.testing.assert_allclose(x.loc[r,'10'],fixed.loc[r,'dynamic'],atol=1e-7)
    np.testing.assert_allclose((fixed.loc[r,'dynamic']-fixed.loc[r,'fixed']).mean(),
        read('fixed_intervals').query('radius==@r and h==-1').delta.item(),atol=1e-7)
p=read('paired').query('radius==10').groupby('h')[['relative_ms','common_ms','corr']].mean()
p['endpoint_ms']=p.common_ms+p.relative_ms/4
print(p, p.common_ms.diff().iloc[1]/p.endpoint_ms.diff().iloc[1])
fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
a,b,c=axes
cold,warm,grey='#00796f','#c25622','#526681'
a.bar([0,1],p.common_ms,color=cold,width=.54,label='Common component')
a.bar([0,1],p.relative_ms/4,bottom=p.common_ms,color=warm,width=.54,label='Difference / 4 (MSE)')
a.set_xticks([0,1],['Now','+6 h'])
a.set_title('Endpoint MSE  /  <10 km')
a.set_ylabel('mm²')
a.set_ylim(0,280)
a.legend(frameon=False,fontsize=9)
for vals,col,label in [(x.loc[10,'diag'],grey,'Independent'),(fixed.loc[10,'fixed'],warm,'Distance only'),
                       (x.loc[10,'10'],cold,'Dynamic A10')]:
    b.plot(range(7),vals,color=col,marker='o',ms=4,label=label)
b.set_title('Pair CRPS  /  <10 km')
b.set_ylabel('mm  ·  lower is better')
b.set_xlabel('Lead (h)')
b.legend(frameon=False,fontsize=9)
for j,row in read('bands').iterrows():
    c.plot([row.space_lo,row.space_hi],[1-j]*2,lw=3,color=[grey,cold][j])
    c.scatter(row.delta,1-j,s=65,color=[grey,cold][j])
c.axvline(0,ls='--',color='grey')
c.set_yticks([0,1],['10–50 km','<10 km'])
c.set_ylim(-.7,1.7)
c.set_title('Dynamic minus distance only')
c.set_xlabel('Δ CRPS (mm)  ·  spatial 95% CI')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x' if ax==c else 'y',alpha=.18)
fig.suptitle('2019 development sites   /   20% network density   /   frozen Space mean',weight='bold')
fig.savefig(root/'transfer.png',dpi=175)
