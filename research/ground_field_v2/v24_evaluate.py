"""Pre-registered v2.4 selection and explicitly development-only diagnostics."""
import json
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.v24 import HybridField
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.refinement import climatology_features
from research.ground_field_v2.v24_run import ROOT,OUT,EVIDENCE
from research.ground_field_v2.v22_run import write
from research.ground_field_v2 import v22_evaluate as ev


def decision(primary_seed_deltas,primary_ci,horizon_deltas,auxiliary):
    return bool(all(v<0 for v in primary_seed_deltas) and primary_ci[1]<0
                and max(horizon_deltas)<=.1
                and all(x['delta_mm']<=.1 and x['ci95_mm'][1]<.15 for x in auxiliary))


def spatial_scores(errors,mask,groups,seed=20261210,n=2000):
    # Resample complete 100 km groups; count all stations of repeated groups.
    _,inv=np.unique(groups,return_inverse=True);ng=inv.max()+1
    rng=np.random.default_rng(seed)
    gw=rng.multinomial(ng,np.full(ng,1/ng),size=n)[:,inv]
    count=mask.sum(1);mse=np.where(mask,errors**2,0).sum(1)/np.maximum(count,1)
    rmse=np.sqrt(mse);valid=count>0
    return np.einsum('ls,rs->r',rmse*valid,gw)/np.maximum(np.einsum('ls,rs->r',valid.astype(float),gw),1)


def development_units(ds):
    frame=pd.read_csv(ds.path/'split.csv',dtype={'station':str})
    dev=frame.loc[frame.role=='dev'].set_index('station',verify_integrity=True)
    return dev.loc[np.asarray(ds.geometry['dev_ids']).astype(str),'unit'].to_numpy()


def select(ds,cfg):
    summary={};groups=development_units(ds)
    for density in (.1,.2,.4):
        differences=[];spaces=[];scores={}
        for seed in cfg['seeds']:
            aa={arm:ev.arrays(arm,seed) for arm in cfg['arms']}
            a,b=aa['hybrid'],aa['latent']
            for key in ('mask','origins','layouts'):np.testing.assert_array_equal(a[key],b[key])
            ix=np.array([str(k).endswith('_'+str(density)) for k in a['layouts']])
            weights=np.r_[np.ones((1,len(a['origins']))),ev.calendar_block_weights(a['origins'],2000,7,20261210)]
            ss={arm:np.stack([ev.macro(x['errors'][ix,...,h],x['mask'][ix,...,h],weights) for h in (0,6)]) for arm,x in aa.items()}
            sp={arm:np.stack([spatial_scores(x['errors'][ix,...,h],x['mask'][ix,...,h],groups) for h in (0,6)]) for arm,x in aa.items()}
            differences.append(ss['hybrid']-ss['latent']);spaces.append(sp['hybrid']-sp['latent'])
            scores[str(seed)]={arm:s[:,0].tolist() for arm,s in ss.items()}
        d=np.mean(differences,0);primary=d.mean(0)
        summary[str(density)]={'scores_h0_F6_mm':scores,'delta_mm':float(primary[0]),
            'h0_F6_delta_mm':d[:,0].tolist(),'seed_delta_mm':[float(x[:,0].mean()) for x in differences],
            'ci95_mm':np.quantile(primary[1:],[.025,.975]).tolist(),
            'spatial_group_ci95_mm':np.quantile(np.mean(spaces,axis=(0,1)),[.025,.975]).tolist()}
    p=summary['0.2'];passed=decision(p['seed_delta_mm'],p['ci95_mm'],p['h0_F6_delta_mm'],[summary['0.1'],summary['0.4']])
    result={'scope':'2019 development,180 origins,9 layouts,2 seeds; not blind or full hourly year',
            'winner':'hybrid' if passed else 'latent','hybrid_passed':passed,'by_density':summary,
            'selection_rule':'20% paired improvement plus horizon protection; both auxiliary densities pass .15mm engineering noninferiority and .10mm point protection',
            'spatial_intervals':'sensitivity, not an additional selection gate',
            'stage2':'not auto-activated; whole-architecture effect only'}
    write(EVIDENCE/'selection.json',result);write(OUT/'selection.json',result)
    return result


def mean_stats(error,mask):
    count=mask.sum();v=error[mask]
    per_count=mask.sum(axis=1);sums=np.where(mask,error**2,0).sum(axis=1)
    macro=float(np.mean(np.sqrt(sums[per_count>0]/per_count[per_count>0]))) if (per_count>0).any() else None
    return {'count':int(count),'station_macro_rmse_mm':macro,
            'micro_rmse_mm':float(np.sqrt(np.mean(v*v))) if count else None,
            'bias_mm':float(v.mean()) if count else None}


def diagnostics(ds,cfg,winner):
    origins,keys=ev.population(cfg,True);q=np.arange(len(ds.geometry['dev']));std=float(ds.std[0])
    geometry=ds.geometry['dev'];a,b=np.triu_indices(len(q),1)
    pair_d=np.linalg.norm(geometry[a,:2]-geometry[b,:2],axis=-1)*1000
    keep=(pair_d>0)&(pair_d<=150);a=a[keep];b=b[keep];pair_d=pair_d[keep]
    months=pd.to_datetime(np.asarray(origins),unit='h').month.to_numpy()
    seasons={'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}
    for seed in cfg['seeds']:
        report_path=EVIDENCE/'diagnostics'/f'{winner}_{seed}.json'
        if report_path.exists():continue
        saved=ev.arrays(winner,seed);net=ev.restore(ds,cfg,winner,seed)
        np.testing.assert_array_equal(saved['origins'],origins)
        np.testing.assert_array_equal(saved['layouts'],keys)
        targets=[];distances=[];heightdiff=[];gates=[]
        with torch.no_grad():
            for key in keys:
                yy=[];dd=[];zz=[];gg=[]
                for issue in origins:
                    obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],q,'dev')
                    active=obs.station_mask[0].cpu().numpy();sg=obs.geometry[0].cpu().numpy()[active]
                    if len(sg):
                        d=np.linalg.norm(geometry[:,None,:2]-sg[None,:,:2],axis=-1)*1000
                        near=d.min(1);dz=np.abs(geometry[:,None,2]-sg[None,:,2])*3000
                        dz=np.where(d==near[:,None],dz,np.inf).min(1)
                    else:near=np.full(len(q),np.inf);dz=np.full(len(q),np.inf)
                    yy.append((y[0]*std+float(ds.mean[0])).cpu().numpy());dd.append(near);zz.append(dz)
                    if isinstance(net,HybridField):
                        net(obs,req);gg.append(net.last_gate[0].reshape(len(q),7,-1).mean(-1).cpu().numpy())
                targets.append(yy);distances.append(dd);heightdiff.append(zz)
                if gg:gates.append(gg)
        target=np.asarray(targets);distance=np.asarray(distances);dz=np.asarray(heightdiff)
        error=saved['errors'];mask=saved['mask'];pred=target+error
        report={'scope':'2019 development,180 origins,9 layouts; signed station differences, not independent derivative truth',
                'by_density':{},'total_missing':int((~mask).sum())}
        for density in (.1,.2,.4):
            ix=np.array([str(k).endswith('_'+str(density)) for k in keys]);e=error[ix];m=mask[ix];y=target[ix];p=pred[ix]
            rows={str(h):mean_stats(e[...,h],m[...,h]) for h in range(7)}
            rows['distance']={};rows['height_difference']={};rows['elevation']={};rows['season']={}
            for name,lo,hi in [('0-50',0,50),('50-100',50,100),('100-200',100,200),('200+',200,np.inf)]:
                valid=(distance[ix]>=lo)&(distance[ix]<hi)
                rows['distance'][name]={str(h):mean_stats(e[...,h],m[...,h]&valid) for h in (0,6)}
            for name,valid in [('le300',dz[ix]<=300),('300-500',(dz[ix]>300)&(dz[ix]<=500)),('gt500',np.isfinite(dz[ix])&(dz[ix]>500))]:
                rows['height_difference'][name]={str(h):mean_stats(e[...,h],m[...,h]&valid) for h in (0,6)}
            for name,valid in [('lt500',geometry[:,2]*3000<500),('500-1500',(geometry[:,2]*3000>=500)&(geometry[:,2]*3000<=1500)),('gt1500',geometry[:,2]*3000>1500)]:
                rows['elevation'][name]={str(h):mean_stats(e[...,h],m[...,h]&valid) for h in (0,6)}
            for name,monthlist in seasons.items():
                valid=np.isin(months,monthlist)[None,:,None]
                rows['season'][name]={str(h):mean_stats(e[...,h],m[...,h]&valid) for h in (0,6)}
            rows['station_difference']={}
            for name,validpair in [('0-50',pair_d<50),('50-150',pair_d>=50)]:
                ai,bi=a[validpair],b[validpair];rows['station_difference'][name]={}
                for h in (0,6):
                    v=m[...,ai,h]&m[...,bi,h];truth=y[...,ai,h]-y[...,bi,h];estimate=p[...,ai,h]-p[...,bi,h]
                    strong=v&(np.abs(truth)>2.)
                    rows['station_difference'][name][str(h)]={'count':int(v.sum()),'rmse_mm':float(np.sqrt(np.mean((estimate[v]-truth[v])**2))) if v.any() else None,
                        'sign_threshold_mm':2.,'sign_count':int(strong.sum()),'sign_accuracy':float(np.mean(np.sign(estimate[strong])==np.sign(truth[strong]))) if strong.any() else None}
            v=m[...,0]&m[...,6];truth=y[...,6]-y[...,0];estimate=p[...,6]-p[...,0];strong=v&(np.abs(truth)>10)
            rows['trend6']={'count':int(v.sum()),'rmse_mm':float(np.sqrt(np.mean((estimate[v]-truth[v])**2))),
                            'strong_count':int(strong.sum()),'strong_direction_accuracy':float(np.mean(np.sign(estimate[strong])==np.sign(truth[strong]))) if strong.any() else None}
            if gates:
                g=np.asarray(gates)[ix];rows['gate_mean_by_lead']=g.mean(axis=(0,1,2)).tolist()
                rows['gate_by_distance']={}
                for name,lo,hi in [('0-50',0,50),('50-100',50,100),('100-200',100,200),('200+',200,np.inf)]:
                    valid=(distance[ix]>=lo)&(distance[ix]<hi)
                    rows['gate_by_distance'][name]={'count':int(valid.sum()),'mean_by_lead':g[valid].mean(0).tolist() if valid.any() else None}
                rows['gate_not_contribution']=True
            report['by_density'][str(density)]=rows
        # Small predeclared diagnostic panel, not used for model selection.
        panel=np.linspace(0,len(origins)-1,12,dtype=int);key='20261210_0.2'
        sensitivity=[];ood={k:[] for k in ('fixed','zero_point','zero_latent')};long_e=[];long_m=[];persist_e=[];clim_e=[]
        coef=np.asarray(cfg['climatology_coefficients']) if 'climatology_coefficients' in cfg else None
        for oi in panel:
            issue=int(origins[oi]);obs,req,y,batch_mask=ds.batch(issue,cfg['split']['layouts'][key],q,'dev')
            geo=req.geometry.detach().clone().requires_grad_(True)
            r=ForecastRequest(geo,req.leads,req.keys,req.target_hours)
            with torch.enable_grad(),sdpa_kernel(SDPBackend.MATH):
                mu=net(obs,r).mean
                grads=torch.stack([torch.autograd.grad(mu[:,:,h].sum(),geo,retain_graph=h<6)[0][...,2] for h in range(7)],-1)*std/3
                sensitivity.append(grads.detach().cpu().numpy())
            with torch.no_grad():
                initial=net(obs,req).mean[...,:1]
                if isinstance(net,HybridField):
                    for mode in ood:
                        net.intervention=mode;ood[mode].append(((net(obs,req).mean-y)*std)[0].cpu().numpy())
                    net.intervention=None
                if issue+48<int(np.datetime64('2020-01-01','h').astype('i8')):
                    ob,rr,yy,mm=ds.batch(issue,cfg['split']['layouts'][key],q,'dev',leads=(12,18,24,36,48))
                    long_e.append(((net(ob,rr).mean-yy)*std)[0].cpu().numpy());long_m.append(mm[0].cpu().numpy())
                    persist_e.append(((initial-yy)*std)[0].cpu().numpy())
                    if coef is not None:
                        gg=np.broadcast_to(geometry[:,None,:],(len(q),5,geometry.shape[1]))
                        hh=np.broadcast_to(issue+np.array([12,18,24,36,48]),(len(q),5))
                        clim=climatology_features(gg,hh)@coef
                        clim_e.append(clim-(yy[0].cpu().numpy()*std+float(ds.mean[0])))
        grad=np.asarray(sensitivity)
        report['height_sensitivity']={'scope':'12 fixed origins,one20%layout,input sensitivity not physical column derivative',
                                     'threshold_mm_per_km':2.,'fraction_above_threshold':float((grad>2).mean()),'mean_mm_per_km':float(grad.mean())}
        report['long_horizon_extrapolation']={str(h):mean_stats(np.asarray(long_e)[None,...,j],np.asarray(long_m)[None,...,j]) for j,h in enumerate((12,18,24,36,48))}
        for j,h in enumerate((12,18,24,36,48)):
            row=report['long_horizon_extrapolation'][str(h)]
            for name,values in [('predicted_h0_persistence',persist_e),('training_climatology',clim_e)]:
                if values:
                    baseline=mean_stats(np.asarray(values)[None,...,j],np.asarray(long_m)[None,...,j])
                    row[name]=baseline
                    ref=baseline['station_macro_rmse_mm']
                    row['rmse_skill_vs_'+name]=1-row['station_macro_rmse_mm']/ref if ref else None
        report['long_horizon_scope']='12 fixed origins,one20%layout,outside trained leads; descriptive skill only; persistence uses model h0, never target station observations'
        report['long_horizon_actual_origins']=len(long_e)
        report['long_horizon_excluded_origins']=len(panel)-len(long_e)
        if isinstance(net,HybridField):
            panel_mask=mask[keys.index(key),panel]
            report['ood_sensitivity']={mode:{str(h):mean_stats(np.asarray(v)[None,...,h],panel_mask[None,...,h]) for h in (0,6)} for mode,v in ood.items()}
        write(report_path,report)
        del net;torch.cuda.empty_cache()


def finish(cfg,status,selection):
    hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('best.pt')}
    write(EVIDENCE/'checkpoint_hashes.json',hashes)
    lines=['# v2.4 development results','','Selected architecture: '+selection['winner'],
           '', '2019 development only: 180 origins, three layouts per density, two seeds. Test stations and 2020 remain locked.',
           '', '| Density | Arm | h0 macro RMSE (mm) | F6 macro RMSE (mm) |','|---|---|---:|---:|']
    for density,row in selection['by_density'].items():
        for arm in cfg['arms']:
            values=np.mean([r[arm] for r in row['scores_h0_F6_mm'].values()],0)
            lines.append(f'| {density} | {arm} | {values[0]:.4f} | {values[1]:.4f} |')
    lines+=['','[Selection and intervals](selection.json) · [Probability comparison](probability_comparison.json)',
            '', 'The selected architecture is best under the registered acceptance rule among these two candidates, not a global optimum. Stage 2 has not run.']
    (EVIDENCE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def publish():
    def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    try:
        if git('diff','--cached','--name-only'):raise RuntimeError('Existing staged changes')
        branch=git('branch','--show-current')
        if branch!='codex/data-compaction-20261127':raise RuntimeError('Branch changed')
        git('add','--',str(EVIDENCE.relative_to(ROOT)))
        if git('diff','--cached','--name-only'):git('commit','-m','research: archive v2.4 hybrid development results')
        git('push','origin',branch);head=git('rev-parse','HEAD');remote=git('ls-remote','origin','refs/heads/'+branch).split()[0]
        write(OUT/'publication.json',{'status':'SYNCED' if head==remote else 'MISMATCH','head':head,'remote':remote})
    except Exception as exc:write(OUT/'publication.json',{'status':'FAILED','error':str(exc)})
