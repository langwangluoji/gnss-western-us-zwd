"""Annual frozen evaluation summaries, paired uncertainty and fixed diagnostics."""
import json
import warnings
from pathlib import Path
import numpy as np
import torch
from research.ground_field_v2.rolling import target_aligned,rolling_metrics,point_metrics,daily_statistics
from research.ground_field_v2.v22_run import write


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    return x


def block_weights(days,reps=2000,seed=20261211):
    rng=np.random.default_rng(seed);w=np.zeros((reps,days),dtype='f8')
    for i in range(reps):
        starts=rng.integers(days,size=(days+6)//7)
        ix=((starts[:,None]+np.arange(7))%days).ravel()[:days]
        w[i]=np.bincount(ix,minlength=days)
    return w


def macro(s,c):
    with np.errstate(invalid='ignore',divide='ignore'):
        r=np.sqrt(np.divide(s,c,out=np.full_like(s,np.nan,dtype='f8'),where=c>0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmean(r,axis=-2)


def paired_intervals(a,b,weights,groups):
    """Inputs day x station x lead sufficient statistics; shared calendar resampling."""
    ds=[]
    for start in range(0,len(weights),100):
        w=weights[start:start+100]
        ds.append(macro(np.einsum('rd,dqh->rqh',w,a['sse']),np.einsum('rd,dqh->rqh',w,a['count']))-
                  macro(np.einsum('rd,dqh->rqh',w,b['sse']),np.einsum('rd,dqh->rqh',w,b['count'])))
    delta=np.concatenate(ds);sa=a['sse'].sum(0);ca=a['count'].sum(0);sb=b['sse'].sum(0);cb=b['count'].sum(0)
    unique=np.unique(groups);rng=np.random.default_rng(20261211);space=[]
    for _ in range(len(weights)):
        ix=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(unique,len(unique),replace=True)])
        space.append(macro(sa[ix],ca[ix])-macro(sb[ix],cb[ix]))
    return {'delta_by_lead_mm':macro(sa,ca)-macro(sb,cb),'time_ci95_by_lead_mm':np.quantile(delta,[.025,.975],axis=0).T,
            'space_ci95_by_lead_mm':np.quantile(space,[.025,.975],axis=0).T,
            'composite_delta_mm':float(np.nanmean(macro(sa,ca)-macro(sb,cb))),
            'time_composite_ci95_mm':np.quantile(delta.mean(1),[.025,.975]),
            'space_composite_ci95_mm':np.quantile(np.asarray(space).mean(1),[.025,.975])}


def diagnostic_panel(ds,nets,cfg,manifest):
    """Fixed 12-origin panel, no selection/tuning on terminal data."""
    key=next(k for k in manifest['layouts'] if k.endswith('_0.2'));context=np.asarray(manifest['layouts'][key])
    geo=ds.geometry[ds.role];cg=ds.geometry['train'];origins=ds.year_hours[np.linspace(0,len(ds.year_hours)-49,12,dtype=int)]
    errors={};sensitivity={};rng=np.random.default_rng(20261211)
    with torch.no_grad():
        for j,issue in enumerate(origins):
            center=j*len(geo)//12;dist=np.linalg.norm(cg[context,:2]-geo[center,:2],axis=1)*1000
            subsets={'normal':context}
            for radius in (50,100,200):
                keep=dist>radius;subsets['hole_'+str(radius)]=context[keep]
                subsets['random_'+str(radius)]=np.sort(rng.choice(context,int(keep.sum()),replace=False))
            for label,ctx in subsets.items():
                # Empty networks are valid model inputs but zero-length tokenization is not.
                if not len(ctx):raise ValueError('Pressure panel removed every condition station')
                obs,req=ds.observations(int(issue),ctx);y,mask=ds.labels(int(issue),np.arange(7))
                for name,(net,_) in nets.items():
                    mu=net(obs,req).mean[0].cpu().numpy().reshape(len(geo),7)*ds.std[0]+ds.mean[0]
                    errors.setdefault((label,name),[]).append(mu-y)
                    if label!='normal':
                        radius=int(label.rsplit('_',1)[1]);local=np.linalg.norm(geo[:,:2]-geo[center,:2],axis=1)*1000<=radius
                        error=mu-y;error[~local]=np.nan
                        errors.setdefault(('local_'+label,name),[]).append(error)
            leads=(0,12,18,24,36,48);obs,req=ds.observations(int(issue),context,leads=leads)
            y,mask=ds.labels(int(issue),leads)
            for name,(net,_) in nets.items():
                mu=net(obs,req).mean[0].cpu().numpy().reshape(len(geo),len(leads))*ds.std[0]+ds.mean[0]
                errors.setdefault(('ood',name),[]).append(mu-y)
            obs,req=ds.observations(int(issue),context,leads=(0,6));plus=geo.copy();minus=geo.copy()
            plus[:,2]+=10/3000;minus[:,2]-=10/3000
            _,rp=ds.observations(int(issue),context,leads=(0,6),geometry=plus)
            _,rm=ds.observations(int(issue),context,leads=(0,6),geometry=minus)
            for name,(net,_) in nets.items():
                gradient=(net(obs,rp).mean-net(obs,rm).mean).cpu().numpy()*ds.std[0]/.02
                sensitivity.setdefault(name,[]).append(gradient)
    result={'origins':origins.tolist(),'layout':key,'pressure_center_indices':[j*len(geo)//12 for j in range(12)],
            'panel':{},'vertical_input_sensitivity_mm_per_km':{},'scope':'Descriptive frozen panel; vertical input sensitivity is not a physical vertical-profile derivative. OOD leads are outside training.'}
    for (label,name),values in errors.items():
        e=np.asarray(values);ls=(0,12,18,24,36,48) if label=='ood' else tuple(range(7))
        result['panel'].setdefault(label,{})[name]={str(h):point_metrics(e[:,:,k]) for k,h in enumerate(ls)}
    for name,values in sensitivity.items():
        v=np.concatenate(values);result['vertical_input_sensitivity_mm_per_km'][name]={'mean':float(v.mean()),'positive_fraction':float((v>0).mean()),'above2_fraction':float((v>2).mean())}
    return result


def align_probability(value):
    n=len(value)-6
    result=np.stack([value[np.arange(n)+6-h,h,:] for h in range(7)],axis=1)
    for h in range(6):result[:,h,5]=value[np.arange(n)+6-(h+1),h,5]
    return result


def probability_intervals(folder,receipt,weights,groups):
    """Paired Rank64 minus diagonal contrasts, fixed means and marginals."""
    result={};rng=np.random.default_rng(20261211);unique=np.unique(groups)
    with np.load(folder/receipt['probability_checkpoint']) as archive:
        z=dict(archive)
        names=sorted(k[:-len('_rank64__time')] for k in z if k.endswith('_rank64__time'))
        for name in names:
            row={}
            for field in ('time','energy','nll'):
                if field=='time':
                    a=align_probability(z[name+'_rank64__time']);b=align_probability(z[name+'_diagonal__time'])
                    count=align_probability(z[name+'_rank64__time_count'])
                    np.testing.assert_array_equal(count,align_probability(z[name+'_diagonal__time_count']))
                else:
                    a=z[name+'_rank64__'+field][6:];b=z[name+'_diagonal__'+field][6:];count=np.ones_like(a)
                delta=a-b;shape=delta.shape[1:];v=delta.reshape(len(weights[0]),24,-1);valid=np.isfinite(v)
                count=np.where(valid,count.reshape(v.shape),0)
                s=(np.where(valid,v,0)*count).sum(1);c=count.sum(1)
                num=weights@s;den=weights@c
                boot=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
                observed=np.divide(s.sum(0),c.sum(0),out=np.full(s.shape[1],np.nan),where=c.sum(0)>0)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    ci=np.nanquantile(boot,[.025,.975],axis=0).T
                row[field]={'delta':observed.reshape(shape or (1,)),'time_ci95':ci.reshape((*shape,2) if shape else (2,))}
            a=np.asarray(receipt['pair_a']);b=np.asarray(receipt['pair_b']);bins=np.asarray(receipt['pair_strata']);sp=[]
            for _ in range(len(weights)):
                drawn=rng.choice(unique,len(unique),replace=True);multiplicity=np.bincount(drawn,minlength=int(groups.max())+1)
                # Edge weighting by mean endpoint group multiplicity; descriptive spatial sensitivity.
                w=(multiplicity[groups[a]]+multiplicity[groups[b]])/2;values=[]
                for k in range(4):
                    use=bins==k;ww=w[use];d=[]
                    for mode in ('rank64','diagonal'):
                        s=z[name+'_'+mode+'__pair_sum'][use,6];c=z[name+'_'+mode+'__pair_count'][use,6]
                        d.append(float(ww@s/(ww@c)) if ww@c>0 else np.nan)
                    values.append(d[0]-d[1])
                sp.append(values)
            row['F6_pair_spatial_sensitivity_ci95']=np.nanquantile(sp,[.025,.975],axis=0).T
            row['scope']='CRPS columns use pooled valid counts and target-hour blocks, increments aligned to interval endpoint; marginalCRPS,pair bins0..3,incrementCRPS; last increment slot missing. NLL/ES use in-year issue hours. ES temporal CI only. Pair spatial endpoint-weight sensitivity is not full-field ES CI.'
            result[name]=row
    return result


def finish_year(ds,nets,cfg,manifest,out,evidence):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from gnss_field.ground_field.data import sha
    truth=ds.truth();n,q=truth.shape;geo=ds.geometry[ds.role];ids=ds.geometry[ds.role+'_ids'].astype(str)
    dates=ds.year_hours.astype('datetime64[h]');months=dates.astype('datetime64[M]').astype(int)%12+1
    cells=np.floor(geo[:,:2]*10).astype(int);_,groups=np.unique(cells,axis=0,return_inverse=True)
    weights=block_weights(n//24,manifest['bootstrap_replicates']);evidence.mkdir(parents=True,exist_ok=True)
    summary={'year':ds.year,'mode':manifest['mode'],'registered_stations':q,'valid_stations':int(np.isfinite(truth).any(0).sum()),
             'valid_station_ids':ids[np.isfinite(truth).any(0)].tolist(),'target_hours':n,'layouts':{},'paired_comparisons':{},
             'probability_comparison':manifest['probability_comparison'],'input_contract':'908 fit condition stations; frozen normalization; ERA5 T/P historical replay',
             'bootstrap':'2000 paired circular 7-calendar-day blocks; 100km projected spatial groups. Per-seed/layout intervals, not independent replications.'}
    monthly={};diagnostic_subset=ids!='GUAX';days={}
    for key in manifest['layouts']:
        folder=out/key;receipt=json.loads((folder/'complete.json').read_text())
        if receipt['origins']!=n+6:raise ValueError('Incomplete annual layout')
        for name,digest in receipt['files'].items():
            if sha(folder/name)!=digest:raise ValueError('Prediction hash mismatch')
        rows={};days[key]={}
        for name in list(nets)+['idw_height3000','climatology']:
            raw=np.load(folder/(name+'.npy'),mmap_mode='r');aligned=target_aligned(raw,n);error=aligned-truth[:,:,None]
            rows[name]=rolling_metrics(aligned,truth,raw)
            rows[name]['excluding_GUAX']={str(h):point_metrics(error[:,diagnostic_subset,h]) for h in range(7)}
            rows[name]['months']={str(m):{str(h):point_metrics(error[months==m,:,h]) for h in (0,6)} for m in range(1,13)}
            rows[name]['seasons']={s:{str(h):point_metrics(error[np.isin(months,ms),:,h]) for h in range(7)} for s,ms in {'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}.items()}
            ctx=np.asarray(manifest['layouts'][key]);distance=np.linalg.norm(geo[:,None,:2]-ds.geometry['train'][ctx][None,:,:2],axis=-1)*1000
            nearest=distance.argmin(1);hd=abs(geo[:,2]-ds.geometry['train'][ctx[nearest],2])*3000
            strata={'layout_nearest_distance_km':(distance.min(1),[50,100,200]),'nearest_height_difference_m':(hd,[300,500]),'elevation_m':(geo[:,2]*3000,[500,1500]),'coast_distance_km':(geo[:,-1]*500,[20,100])}
            rows[name]['geometry_strata']={label:{str(k):{str(h):point_metrics(error[:,np.digitize(v,cuts)==k,h]) for h in (0,6)} for k in range(len(cuts)+1)} for label,(v,cuts) in strata.items()}
            rows[name]['geometry_scope']='Fixed layout geometry; not time-varying availability-adjusted nearest station.'
            days[key][name]=daily_statistics(error,truth)
            if ds.year==2019 and name in nets:
                historical=Path(__file__).resolve().parents[2]/Path(manifest['models'][name]['mean']['path']).parent/'mean_evaluation.npz'
                with np.load(historical) as z:
                    layout_index=list(z['layouts']).index(key);oi=z['origins']-ds.year_hours[0]+6
                    sampled=raw[oi]-np.stack([ds.labels(int(t),np.arange(7))[0] for t in z['origins']])
                    original=z['errors'][layout_index];m=z['mask'][layout_index]
                    difference=abs(sampled-original)[m]
                    rows[name]['historical_180_panel']={'origins':len(oi),'max_prediction_replay_difference_mm':float(difference.max()),
                        'rmse_macro_by_lead_mm':{str(h):point_metrics(sampled[:,:,h],m[:,:,h]) for h in range(7)}}
                    if difference.max()>.002:raise ValueError('Frozen historical replay differs beyond float32 tolerance')
            monthly.setdefault(name,[]).append([rows[name]['months'][str(m)]['6'].get('rmse_macro_mm',np.nan) for m in range(1,13)])
            del aligned,error
        summary['layouts'][key]={'means':rows,'probability':json.loads((folder/'probability_summary.json').read_text())}
        contrasts={}
        for seed in (17,42):
            for a,b in [('v24_hybrid','v24_latent'),('v25_tp','v24_hybrid')]:
                contrasts[f'{a}_minus_{b}_{seed}']=paired_intervals(days[key][f'{a}_{seed}'],days[key][f'{b}_{seed}'],weights,groups)
        summary['paired_comparisons'][key]=contrasts
        summary['layouts'][key]['probability_paired_intervals']=probability_intervals(folder,receipt,weights,groups)
        write(evidence/'summary_partial.json',clean(summary))
        print(json.dumps({'stage':'annual_summary','year':ds.year,'layout':key}),flush=True)
    summary['diagnostic_panel']=diagnostic_panel(ds,nets,cfg,manifest)
    fig,ax=plt.subplots(figsize=(9,4))
    for name,values in monthly.items():ax.plot(range(1,13),np.nanmean(values,0),label=name)
    ax.set(xlabel='Month',ylabel='F6 station-macro RMSE (mm)',title=str(ds.year)+' hourly rolling evaluation');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(evidence/'monthly_rmse.png',dpi=150);plt.close(fig)
    station=int(np.isfinite(truth).sum(0).argmax());delta=np.abs(truth[6:,station]-truth[:-6,station]);center=int(np.nanargmax(delta))+6
    begin=max(0,min(n-168,center-84));ix=np.arange(begin,begin+168);key=next(k for k in manifest['layouts'] if k.endswith('_0.2'))
    fig,ax=plt.subplots(figsize=(11,4));ax.plot(dates[ix],truth[ix,station],color='black',label='Observed')
    for name in nets:
        a=target_aligned(np.load(out/key/(name+'.npy'),mmap_mode='r'),n);line=ax.plot(dates[ix],a[ix,station,6],label=name+' F6',alpha=.8)[0]
        ax.plot(dates[ix],a[ix,station,0],linestyle=':',color=line.get_color(),label=name+' h0',alpha=.8)
    ax.set(ylabel='ZWD (mm)',title=f'{ds.year} {ids[station]} fixed descriptive rapid-change case');ax.legend(fontsize=7,ncol=3);fig.autofmt_xdate();fig.tight_layout();fig.savefig(evidence/'case_7days.png',dpi=150);plt.close(fig)
    summary['case']={'station':ids[station],'start_hour':int(ds.year_hours[begin]),'selection':'Most observed station, greatest absolute observed six-hour change; descriptive only'}
    write(evidence/'summary.json',clean(summary))
    lines=[f'# {ds.year} 冻结模型全年滚动评价','',f'覆盖 {n} 个目标小时、{q} 个注册站，其中 {summary["valid_stations"]} 站有有效标签；9 套布局、双种子。',
           '', '模型保持冻结，条件数据来自 908 个拟合站。v2.5 T/P 为 ERA5 辅助历史回放。2020 结果属于开发后冻结全年评价，历史上已有该年份数据暴露。',
           '', '| 模型 | h0 RMSE (mm) | F6 RMSE (mm) |','|---|---:|---:|']
    ranking={}
    for model in ('v24_latent','v24_hybrid','v25_tp'):
        values=[]
        for key,row in summary['layouts'].items():
            if not key.endswith('_0.2'):continue
            for seed in (17,42):values.append([row['means'][f'{model}_{seed}']['leads'][str(h)]['rmse_macro_mm'] for h in range(7)])
        v=np.mean(values,0);ranking[model]=float(v.mean());lines.append(f'| {model} | {v[0]:.4f} | {v[6]:.4f} |')
    summary['primary_20percent_composite_ranking_mm']=ranking
    write(evidence/'summary.json',clean(summary))
    lines+=['', '表中为 20% 主密度三布局、双种子均值。完整逐时效、季节、月份、几何分层、修正与自纠错指标见 summary.json；配对时间块与空间组区间按种子和布局分别报告。',
            '', manifest['probability_comparison'],'','![逐月误差](monthly_rmse.png)','','![七日过程](case_7days.png)','',
            '终评排序用于报告冻结模型的表现，不用于再次调参或修改模型。']
    (evidence/f'REPORT_{ds.year}_ROLLING.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
