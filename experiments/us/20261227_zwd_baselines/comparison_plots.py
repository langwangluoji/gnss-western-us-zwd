"""Recreate the two comparison plates using public, aggregate records only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '20261225_field_learning/evidence'
COL = dict(graph='#0072B2',trees='#156B89',attention='#2B3A4A',kriging='#C65209',
           fixed='#626974',effect='#007F63',interaction='#854495',wave='#B04F86')
INK='#172D43'
SUB='#405569'
GRID='#D7E0E7'
FONT='Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
mpl.rcParams.update({'font.family':FONT, 'font.size':7.2,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.labelcolor':SUB,'text.color':INK,'xtick.color':SUB,'ytick.color':SUB,
    'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'svg.fonttype':'none',
    'xtick.major.pad':2.5,'ytick.major.pad':3,'svg.hashsalt':'gnss-west-20261227'})

def say(f,x,y,s,size=7.2,bold=False,c=INK,ha='left'):
    f.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',c=c,
           va='center',ha=ha)

def heading(f,x,y,k,title):
    say(f,x,y,k,10.1,True,COL['graph'])
    say(f,x+.033,y,title,8.8,True)

def line(f,x1,y1,x2,y2,color=GRID):
    f.add_artist(Line2D([x1,x2],[y1,y2],color=color,transform=f.transFigure,lw=.58))

def save(f,root,prefix):
    root.mkdir(exist_ok=True,parents=True)
    for ext in ['png','pdf','svg']:
        f.savefig(root/(prefix+'.'+ext),dpi=450,facecolor='white')
    plt.close(f)

def figure9(root):
    rows=pd.read_csv(OLD/'means.csv',dtype={'model':str}).query(
        "region=='all'").set_index('model')
    ci=pd.read_csv(OLD/'mean_ci.csv').query(
        "region=='all' and sampling=='two_way' and endpoint=='now'").set_index('name')
    f=plt.figure(figsize=(160/25.4,88/25.4))
    heading(f,.002,.958,'a','Error by forecast lead')
    heading(f,.428,.958,'b','Paired differences at reconstruction')
    say(f,.005,.887,'Station-mean RMSE (mm)',7.3,False,SUB)
    ax=f.add_axes([.052,.453,.325,.377])
    ax.set(xlim=(-.17,6.14),ylim=(10.2,17.65),xticks=range(7),yticks=[11,13,15,17])
    ax.grid(axis='y',lw=.55,c=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel('Lead (h)',fontsize=7.3,labelpad=1.5)
    say(f,.042,.296,'Model',7.1,True)
    say(f,.29,.296,'0 h',7.1,True,ha='right')
    say(f,.39,.296,'1–6 h',7.1,True,ha='right')
    line(f,.005,.265,.393,.265)
    roster=[('111','Full graph','graph','o','-'),('attention','Attention','attention','s','--'),
            ('wave','Adapted Wave','wave','v','-.'),('kriging','Kriging','kriging','D',':')]
    for i,(name,label,key,m,ls) in enumerate(roster):
        co=COL[key]
        vals=rows.loc[name,['now']+['h%d'%k for k in range(1,7)]].to_numpy(float)
        ax.plot(range(7),vals,marker=m,c=co,lw=1.45 if not i else 1.08,ls=ls,ms=4.,
                mew=.45,mec='white',zorder=5-i)
        y=.225-i*.058
        f.add_artist(Line2D([.007,.021,.035],[y]*3,transform=f.transFigure,
                        marker=m,markevery=[1],c=co,ms=4,ls=ls,lw=1.12,mec='white',mew=.38))
        say(f,.043,y,label,7.05,i==0)
        say(f,.290,y,'%.3f'%vals[0],7.12,i==0,ha='right')
        say(f,.390,y,'%.3f'%vals[1:].mean(),7.12,i==0,ha='right')
    line(f,.408,.04,.408,.92)
    ax=f.add_axes([.620,.18,.172,.657])
    ax.set(xlim=(-3.18,1.04),ylim=(0,1),xticks=[-3,-2,-1,0,1],yticks=[])
    ax.grid(axis='x',lw=.5,c=GRID)
    ax.axvline(0,lw=.7,ls=(0,(2,1.8)),c=SUB)
    ax.set_axisbelow(True)
    say(f,.430,.885,'Full graph minus control',7.2,True,SUB)
    say(f,.995,.885,'Difference [95% CI]',7.1,True,SUB,'right')
    say(f,.430,.595,'Switch on minus off',7.2,True,COL['effect'])
    say(f,.430,.306,'Interaction',7.2,True,COL['interaction'])
    for y,label,name,key,m in [
        (.803,'Kriging','111-kriging','kriging','D'),(.732,'Adapted Wave','111-wave','wave','v'),
        (.661,'Attention','111-attention','attention','s'),(.524,'G   Messages','G','effect','o'),
        (.453,'Q   Query score','Q','effect','o'),(.382,'H   Height scale','H','effect','o'),
        (.234,'G × Q','GQ','interaction','D')]:
        c=COL[key]
        r=ci.loc[name]
        low,high=(r.lo,r.hi) if name=='GQ' else (r.sim_lo,r.sim_hi)
        val=r.estimate
        assert low<=val<=high and (pd.isna(r.sim_lo)==(name=='GQ'))
        ax.errorbar(val,(y-.18)/.657,xerr=[[val-low],[high-val]],color=c,fmt=m,ms=4,
                    elinewidth=1.09,capsize=2.,mew=.83,mfc='white' if name=='GQ' else c)
        say(f,.430,y,label,7.15,False)
        say(f,.997,y,f'{val:.3f} [{low:.3f}, {high:.3f}]'.replace('-','−'),6.72,False,INK,'right')
    for y in (.624,.346):
        line(f,.43,y,.60,y)
        line(f,.809,y,.996,y)
    say(f,.710,.095,'RMSE difference (mm)',7.1,False,SUB,'center')
    say(f,.432,.034,'Simultaneous intervals for six contrasts. G × Q is pointwise.',6.83,False,SUB)
    save(f,root,'Fig09_primary')

def figure10(root):
    x=pd.read_csv(HERE/'gnss_intervals.csv',dtype={'name':str}).set_index('name')
    y=pd.read_csv(HERE/'sounding_intervals.csv',dtype={'name':str})
    y=y.loc[y['sample'].eq('all') & y.minimum.eq(1)].set_index('name')
    corrected=pd.read_csv(HERE/'sounding_residual.csv').loc[lambda df: df.minimum.eq(1)].set_index('name')
    y=pd.concat([y,corrected.loc[['gpt3_an_ok','gpt3_saas_ok']]])
    f=plt.figure(figsize=(165/25.4,99/25.4))
    heading(f,.308,.952,'a','GNSS at 148 new sites')
    heading(f,.673,.952,'b','19 radiosonde sites')
    say(f,.01,.95,'Observation inputs',8.8,True)
    say(f,.01,.898,'Reconstruction at 0 h',7.2,False,SUB)
    say(f,.343,.898,'264,853 records  ·  2025–26',7.1,False,SUB)
    say(f,.706,.898,'39,438 launches  ·  2022–25',7.1,False,SUB)
    line(f,.01,.861,.995,.861)
    for v,t in [(.82,'Seasonal grid only'),(.628,'Current reference reports'),(.387,'Reference histories'),(.192,'Local launch measurement')]:
        say(f,.01,v,t,7.35,True,SUB)
    for center in [.723,.507,.289,.119]:
        h={.723:.116,.507:.166,.289:.116,.119:.056}[center]
        f.add_artist(Rectangle((.006,center-h/2),.988,h,transform=f.transFigure,facecolor='#F3F6F9',ec='none',zorder=-2))
    rows=[
        (.75,'GPT3 + Askne–Nordius','gpt3_an','gpt3','fixed','o'),
        (.697,'GPT3 + Saastamoinen','gpt3_saas','saas_gpt3','fixed','^'),
        (.56,'Kriging','kriging','kriging','kriging','D'),
        (.507,'Askne–Nordius + residual','gpt3_an_ok','gpt3_an_ok','kriging','o'),
        (.454,'Saastamoinen + residual','gpt3_saas_ok','gpt3_saas_ok','kriging','^'),
        (.316,'Kriging + XGBoost','trees',None,'trees','^'),
        (.263,'Full graph','111','111','graph','o'),
        (.119,'Saastamoinen at launch',None,'saas_surface','interaction','D')]
    for y0,lab,*_ in rows:
        say(f,.022,y0,lab,7.24,lab=='Full graph',COL['graph'] if lab=='Full graph' else INK)
    for i,d in enumerate([x,y]):
        left=[.305,.668][i]
        ax=f.add_axes([left,.076,.253,.758])
        ax.patch.set_visible(False)
        ax.set(xlim=(0,53),xticks=range(0,51,10),yticks=[],ylim=(0,1))
        ax.grid(axis='x',c=GRID,lw=.55)
        ax.set_axisbelow(True)
        for ypos,label,gn,rs,c,m in rows:
            key=[gn,rs][i];co=COL[c]
            right=left+.319
            if key is None:
                say(f,right,ypos,'—',7.2,False,SUB,'right')
                continue
            r=d.loc[key]
            ax.errorbar(r.estimate,(ypos-.076)/.758,xerr=[[r.estimate-r.lo],[r.hi-r.estimate]],
                        fmt=m,c=co,ms=4.25,elinewidth=1.1,capsize=2.1,mew=.85,
                        mfc='white' if c in ('fixed','interaction') or key.endswith('_ok') else co)
            say(f,right,ypos,f'{r.estimate:.3f}',7.23,key=='111',co if key=='111' else INK,'right')
        say(f,left+.128,.012,'Station-mean RMSE (mm)',7.08,False,SUB,'center')
    line(f,.647,.065,.647,.855)
    save(f,root,'Fig10_empirical')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    out=ap.parse_args().output
    figure9(out)
    figure10(out)
