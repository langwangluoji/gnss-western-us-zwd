"""Development selection, calibration-only fusion, and fixed-marginal Gaussian audit."""
import copy
import json
import math
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gnss_field.ground_field.refinement import CalibratedField
from gnss_field.ground_field.model import gaussian_nll
from gnss_field.ground_field.statistics import calendar_block_weights
from research.ground_field_v2.run import metrics,crps
from research.ground_field_v2.refine import population,pairs,cached_calibration,calibration_monitor,calibration_score,draw
from research.ground_field_v2.refine_evaluate import macro,pair_average,interval
from research.ground_field_v2.v22_run import ROOT,OUT,EVIDENCE,OLD,build,evaluate,sha,write


def arrays(arm,seed):
    with np.load(OUT/'mean'/f'{arm}_{seed}'/'mean_evaluation.npz') as f:return {k:f[k] for k in f.files}


def mean_score(cfg,arm):
    values=[]
    for seed in cfg['seeds']:
        a=arrays(arm,seed);ix=np.array([k.endswith('_0.2') for k in a['layouts']])
        values.extend(float(macro(a['errors'][ix,...,h],a['mask'][ix,...,h],np.ones((1,len(a['origins']))))[0]) for h in (0,6))
    return float(np.mean(values))


def stage2_gate(seed_reference,ci_reference,seed_latent,ci_latent,h0_delta):
    return bool(all(x<0 for x in seed_reference) and ci_reference[1]<0 and
                all(x<0 for x in seed_latent) and ci_latent[1]<0 and h0_delta<=.2)


def select(cfg,arms,stage,stage2=False):
    stage2=stage2 or stage=='stage2';result={'stage':stage,'comparisons':[],'accepted':[],'population':'2019 development; no independent confirmation'}
    for arm in arms:
        reference='history' if arm=='rollout' else 'latent'
        differences=[];base_differences=[]
        for seed in cfg['seeds']:
            a=arrays(arm,seed);b=arrays(reference,seed);base=arrays('latent',seed)
            for x in (b,base):
                for key in ('origins','layouts','mask'):np.testing.assert_array_equal(a[key],x[key])
            ix=np.array([k.endswith('_0.2') for k in a['layouts']]);w=calendar_block_weights(a['origins'],2000,7,20261209);w=np.r_[np.ones((1,len(a['origins']))),w]
            def score(x):return np.stack([macro(x['errors'][ix,...,h],x['mask'][ix,...,h],w) for h in (0,6)])
            sa=score(a);differences.append(sa-score(b));base_differences.append(sa-score(base))
        delta=np.mean(differences,0);base_delta=np.mean(base_differences,0);composite=delta.mean(0)
        # Bonferroni simultaneous percentile intervals within the prespecified stage.
        # Rollout has two required contrasts: improvement over history AND latent.
        comparisons=max(len(arms)+(1 if 'rollout' in arms else 0),1)
        tail=.025/comparisons;target=delta[1] if stage2 else composite
        adjusted=np.quantile(target[1:],[tail,1-tail]);seed_target=[d[1,0] if stage2 else d[:,0].mean() for d in differences]
        accepted=all(v<0 for v in seed_target) and adjusted[1]<0 and base_delta[0,0]<=(.2 if stage2 else .1)
        if stage2:accepted=stage2_gate(seed_target,adjusted,[d[1,0] for d in base_differences],np.quantile(base_delta[1,1:],[tail,1-tail]),base_delta[0,0])
        if not stage2:accepted=accepted and base_delta[1,0]<=.1
        record={'arm':arm,'reference':reference,'composite_delta_mm':float(base_delta[:,0].mean()),'reference_composite_delta_mm':float(composite[0]),'h0_delta_mm':float(delta[0,0]),'F6_delta_mm':float(delta[1,0]),
                'h0_delta_vs_latent_mm':float(base_delta[0,0]),'seed_primary_deltas':seed_target,
                'F6_delta_vs_latent_mm':float(base_delta[1,0]),'F6_vs_latent_adjusted_interval':{'low':float(np.quantile(base_delta[1,1:],tail)),'high':float(np.quantile(base_delta[1,1:],1-tail))},
                'primary_ci95':interval(target[1:]),'stage_adjusted_interval':{'low':float(adjusted[0]),'high':float(adjusted[1])},'accepted':bool(accepted)}
        result['comparisons'].append(record)
        if accepted:result['accepted'].append(record)
    write(OUT/(stage+'_selection.json'),result);write(EVIDENCE/(stage+'_selection.json'),result);return result


def restore(ds,cfg,arm,seed):
    net=build(ds,cfg,arm,seed);state=torch.load(OUT/'mean'/f'{arm}_{seed}'/'best.pt',map_location=ds.device,weights_only=True)
    net.load_state_dict(state['model']);return net.eval()


def fusion(ds,cfg):
    folder=OUT/'fusion';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        write(EVIDENCE/'fusion.json',json.loads((folder/'complete.json').read_text()));return
    report={};rng_seed=20261209
    for seed in cfg['seeds']:
        point=restore(ds,cfg,'point',seed);latent=restore(ds,cfg,'latent',seed);rng=np.random.default_rng(rng_seed)
        errors=[];masks=[]
        with torch.no_grad():
            for _ in range(256):
                (obs,req,y,mask),_=draw(ds,cfg,rng,'calibration')
                errors.append(torch.stack([point(obs,req).mean-y,latent(obs,req).mean-y])[...,0,:,:].cpu().numpy())
                masks.append(mask[0].cpu().numpy())
        # axes: batch, model, query, horizon. Both parents exclude calibration labels.
        e=np.stack(errors);m=np.stack(masks);grid=np.linspace(0,1,11)
        loss=np.stack([np.where(m,(w*e[:,0]+(1-w)*e[:,1])**2,0).sum((0,1))/np.maximum(m.sum((0,1)),1) for w in grid])
        weights=grid[loss.argmin(0)]
        a=arrays('point',seed);b=arrays('latent',seed)
        for key in ('mask','origins','layouts'):np.testing.assert_array_equal(a[key],b[key])
        mixed=weights*a['errors']+(1-weights)*b['errors']
        np.savez_compressed(folder/f'evaluation_{seed}.npz',errors=mixed,mask=a['mask'],origins=a['origins'],layouts=a['layouts'])
        report[str(seed)]={'point_weights':weights.tolist(),'weights_fit':'120 calibration stations 2016-2018;256 fixed batches','by_layout':{k:metrics(mixed[i],a['mask'][i]) for i,k in enumerate(a['layouts'])}}
    write(folder/'complete.json',report);write(EVIDENCE/'fusion.json',report)


def energy_score(error,factor,diag,mask,seed,count=64):
    """Unbiased ensemble Energy Score divided by sqrt(valid dimension), in mm."""
    valid=mask&torch.isfinite(error)
    if not valid.any():return float('nan')
    error=error[valid];factor=factor[valid];diag=diag[valid]
    gen=torch.Generator(device=error.device);gen.manual_seed(seed)
    z=torch.randn(count,64,device=error.device,generator=gen)[:,:factor.shape[-1]]
    eps=torch.randn(count,len(error),device=error.device,generator=gen)
    residual=z@factor.T+eps*diag+error
    first=torch.linalg.vector_norm(residual,dim=-1).mean()
    second=torch.pdist(residual).mean()*.5
    return float((first-second)/math.sqrt(len(error)))


def optimize(net,cache,validation,ds,cfg,folder,stage):
    folder.mkdir(parents=True,exist_ok=True);module=net.scale if stage=='scale' else net.correlation
    opt=torch.optim.AdamW(module.parameters(),lr=.0003,weight_decay=.01);rng=np.random.default_rng(20261209)
    path=folder/(stage+'.pt');first=0;best=calibration_score(net,validation,ds,stage!='scale');best_state=copy.deepcopy(module.state_dict());best_step=0
    if path.exists():
        saved=torch.load(path,map_location=ds.device,weights_only=True);first=saved['step'];best=saved['best'];best_state=saved['best_state'];best_step=saved['best_step']
        module.load_state_dict(saved['last']);opt.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng']
    for step in range(first,2000):
        feat,mu,y,mask=cache[int(rng.integers(len(cache)))];f,d=net.distribution(feat);opt.zero_grad(set_to_none=True)
        s=(f.square().sum(-1)+d.square()).sqrt()
        loss=(.5*((y[mask]-mu[mask])/s[mask]).square()+s[mask].log()).mean() if stage=='scale' else gaussian_nll(mu,f,d,y,mask)
        if not torch.isfinite(loss):raise FloatingPointError('Probability loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(module.parameters(),1,error_if_nonfinite=True);opt.step()
        if (step+1)%250==0:
            score=calibration_score(net,validation,ds,stage!='scale')
            if score<best:best=score;best_state=copy.deepcopy(module.state_dict());best_step=step+1
            tmp=path.with_suffix('.tmp');torch.save({'last':module.state_dict(),'best_state':best_state,'optimizer':opt.state_dict(),'step':step+1,'best':best,'best_step':best_step,'rng':rng.bit_generator.state},tmp);tmp.replace(path)
            print(json.dumps({'stage':stage,'rank':net.correlation[-1].out_features,'step':step+1,'best':best}),flush=True)
    module.load_state_dict(best_state)
    return {'best_score':best,'best_step':best_step,'updates':2000}


def calibrate(ds,cfg,arm,seed):
    folder=OUT/'calibration'/f'{arm}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    base=restore(ds,cfg,arm,seed);initial={k:v.clone() for k,v in base.state_dict().items()}
    torch.manual_seed(seed+500);scale_net=CalibratedField(base,rank=32).to(ds.device)
    cache=cached_calibration(base,ds,cfg,seed);validation=calibration_monitor(base,ds,cfg)
    scale_report=optimize(scale_net,cache,validation,ds,cfg,folder,'scale');nets={}
    for rank in (32,64):
        torch.manual_seed(seed+rank);net=CalibratedField(base,rank=rank).to(ds.device);net.scale.load_state_dict(scale_net.scale.state_dict());net.freeze_scale();net.use_correlation=True
        rankfolder=folder/f'rank{rank}';report=optimize(net,cache,validation,ds,cfg,rankfolder,'correlation')
        assert all(torch.equal(v,initial[k]) for k,v in base.state_dict().items()),'Frozen mean changed'
        torch.save({'model':net.state_dict(),'architecture':cfg['arms'][arm],'rank':rank,'seed':seed},rankfolder/'best.pt')
        write(rankfolder/'complete.json',{'scale':scale_report,'correlation':report,'checkpoint_sha256':sha(rankfolder/'best.pt'),'mean_unchanged':True})
        nets[rank]=net
    return nets


def probability(ds,cfg,arm,seed,nets):
    folder=OUT/'calibration'/f'{arm}_{seed}'
    if (folder/'probability.json').exists():
        write(EVIDENCE/'probability'/f'{arm}_{seed}.json',json.loads((folder/'probability.json').read_text()));return
    origins,keys=population(cfg,True);query=np.arange(len(ds.geometry['dev']));a,b,strata=pairs(ds);std=float(ds.std[0])
    modes=('diagonal','rank32','rank64');report={};pair_scores={k:[] for k in modes};increments={k:[] for k in modes};energy={k:[] for k in modes};error_arrays=[];mask_arrays=[]
    expected=arrays(arm,seed);base=nets[32].mean_model.eval()
    with torch.no_grad():
        for li,key in enumerate(keys):
            rows={k:[] for k in modes};pp={k:[] for k in modes};ii={k:[] for k in modes};es={k:[] for k in modes};ee=[];mm=[]
            for oi,issue in enumerate(origins):
                obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],query,'dev');pred=base(obs,req)
                e=((pred.mean-y)*std)[0];valid=mask[0];err=e.cpu().numpy();v=valid.cpu().numpy()
                np.testing.assert_allclose(err,expected['errors'][li,oi],atol=1e-4,rtol=1e-5);np.testing.assert_array_equal(v,expected['mask'][li,oi]);ee.append(err);mm.append(v)
                marginal=None
                for mode in modes:
                    net=nets[64 if mode=='rank64' else 32];net.use_correlation=mode!='diagonal'
                    f,d=net.distribution(pred.features);f=f*std;d=d*std
                    ff=f[0].reshape(len(query),7,-1);dd=d[0].reshape(len(query),7);variance=ff.square().sum(-1)+dd.square()
                    if marginal is None:marginal=variance
                    else:torch.testing.assert_close(variance,marginal,atol=1e-4,rtol=2e-5)
                    sigma=variance.sqrt().cpu().numpy()
                    pairvar=((ff[a,6]-ff[b,6])**2).sum(-1)+dd[a,6]**2+dd[b,6]**2
                    pc=crps(err[a,6]-err[b,6],pairvar.sqrt().cpu().numpy());pp[mode].append(np.where(v[a,6]&v[b,6],pc,np.nan))
                    incvar=((ff[:,1:]-ff[:,:-1])**2).sum(-1)+dd[:,1:]**2+dd[:,:-1]**2
                    inc=crps(err[:,1:]-err[:,:-1],incvar.sqrt().cpu().numpy());ii[mode].append(np.where(v[:,1:]&v[:,:-1],inc,np.nan))
                    es[mode].append(energy_score(e.flatten(),f[0],d[0],valid.flatten(),seed*100000+li*1000+oi))
                    nll=float(gaussian_nll(e.flatten()[None],f,d,torch.zeros_like(e).flatten()[None],valid.flatten()[None]))
                    row={'nll':nll}
                    for h in (0,6):
                        vv=v[:,h];s=sigma[vv,h];er=err[vv,h]
                        row[str(h)]={'count':int(vv.sum()),'crps_sum':float(crps(er,s).sum()),'coverage_sum':int((np.abs(er)<=1.644853627*s).sum()),'width_sum':float((2*1.644853627*s).sum())}
                    rows[mode].append(row)
            report[key]={};error_arrays.append(ee);mask_arrays.append(mm)
            for mode in modes:
                r={'joint_nll':float(np.mean([row['nll'] for row in rows[mode]])), 'energy_score_rms_mm':float(np.nanmean(es[mode])),
                   'pair_F6_crps_mm':pair_average(np.asarray(pp[mode])[None],strata),'hourly_increment_crps_mm':float(np.nanmean(ii[mode])),
                   'pair_valid_count':np.isfinite(pp[mode]).sum(0).tolist(),
                   'pair_crps_by_distance_bin':{str(k):pair_average(np.asarray(pp[mode])[None,:,:,][...,strata==k],strata[strata==k]) for k in np.unique(strata)}}
                for h in ('0','6'):
                    count=sum(row[h]['count'] for row in rows[mode]);r[h]={'valid_keys':count,**{dest:sum(row[h][src] for row in rows[mode])/max(count,1) for dest,src in [('crps_mm','crps_sum'),('coverage90','coverage_sum'),('width90_mm','width_sum')]}}
                report[key][mode]=r;pair_scores[mode].append(pp[mode]);increments[mode].append(ii[mode]);energy[mode].append(es[mode])
    np.savez_compressed(folder/'probability.npz',**{k:np.asarray(v) for k,v in pair_scores.items()},**{k+'_increments':np.asarray(v) for k,v in increments.items()},**{k+'_energy':np.asarray(v) for k,v in energy.items()},errors=np.asarray(error_arrays),mask=np.asarray(mask_arrays),origins=origins,layouts=np.array(keys),strata=strata,pair_a=a,pair_b=b)
    write(folder/'probability.json',{'same_mean_and_marginals_verified':True,'energy_definition':'64-member unbiased Energy Score / sqrt(valid coordinates)','by_layout':report})
    write(EVIDENCE/'probability'/f'{arm}_{seed}.json',json.loads((folder/'probability.json').read_text()))


def spatial_pair_weights(station_weights,a,b,units):
    return np.where(units[a]==units[b],station_weights[a],station_weights[a]*station_weights[b])


def weighted_pair_score(values,strata,station_weights,a,b,time_weights,units=None):
    valid=np.isfinite(values);count=(valid*time_weights[None,:,None]).sum(1)
    avg=(np.nan_to_num(values)*time_weights[None,:,None]).sum(1)/np.maximum(count,1)
    pairw=station_weights[a]*station_weights[b] if units is None else spatial_pair_weights(station_weights,a,b,units)
    result=[]
    for k in np.unique(strata):
        w=pairw[None]*(count>0)*(strata[None]==k)
        if w.sum():result.append(float((w*avg).sum()/w.sum()))
    return float(np.mean(result)) if result else float('nan')


def sensitivity(ds,cfg,arm):
    frame=pd.read_csv(ds.path/'split.csv');units=frame.loc[frame.role=='dev','unit'].to_numpy();_,inv=np.unique(units,return_inverse=True);n=inv.max()+1
    all_results={};data=[]
    for seed in cfg['seeds']:
        with np.load(OUT/'calibration'/f'{arm}_{seed}'/'probability.npz') as f:data.append({k:f[k] for k in f.files})
    ix=np.array([k.endswith('_0.2') for k in data[0]['layouts']]);weights=calendar_block_weights(data[0]['origins'],2000,7,20261209)
    rng=np.random.default_rng(20261209);space=np.stack([np.bincount(rng.integers(n,size=n),minlength=n)[inv] for _ in range(2000)])
    for mode in ('rank32','rank64'):
        time_delta=[];space_delta=[];energy_delta=[];inc_delta=[]
        for i in range(2000):
            td=[];sd=[];ed=[];idd=[]
            for d in data:
                args=(d['strata'],np.ones(len(units)),d['pair_a'],d['pair_b'],weights[i])
                td.append(weighted_pair_score(d[mode][ix],*args)-weighted_pair_score(d['diagonal'][ix],*args))
                args=(d['strata'],space[i],d['pair_a'],d['pair_b'],np.ones(len(weights[i])),inv)
                sd.append(weighted_pair_score(d[mode][ix],*args)-weighted_pair_score(d['diagonal'][ix],*args))
                dif=d[mode+'_energy'][ix]-d['diagonal_energy'][ix];ed.append(float(np.sum(dif*weights[i][None])/max(3*weights[i].sum(),1)))
                dif=d[mode+'_increments'][ix]-d['diagonal_increments'][ix];w=weights[i][None,:,None,None];idd.append(float(np.nansum(dif*w)/max(np.sum(np.isfinite(dif)*w),1)))
            time_delta.append(np.mean(td));space_delta.append(np.mean(sd));energy_delta.append(np.mean(ed));inc_delta.append(np.mean(idd))
        delta=np.mean([pair_average(d[mode][ix],d['strata'])-pair_average(d['diagonal'][ix],d['strata']) for d in data])
        all_results[mode]={'pair_F6_delta_mm':float(delta),'time_ci95':interval(time_delta),'spatial_group_ci95':interval(space_delta),'energy_time_ci95':interval(energy_delta),'increment_time_ci95':interval(inc_delta)}
    write(EVIDENCE/'probability_comparison.json',{'scope':'development; fixed mean/marginals; 2000 draws','spatial_groups':int(n),'modes':all_results})


def final_probability(ds,cfg,arm):
    for seed in cfg['seeds']:
        nets=calibrate(ds,cfg,arm,seed);probability(ds,cfg,arm,seed,nets)
    sensitivity(ds,cfg,arm)


def archive(cfg,receipt):
    write(EVIDENCE/'completion.json',receipt)
    hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('best.pt')}
    write(EVIDENCE/'checkpoint_hashes.json',hashes)
    lines=['# Ground Field v2.2 完成报告','','全部结果均为2019开发评价；2020及测试站标签保持隔离。','',
           '| 模型 | h0 站宏 RMSE/mm | F6 站宏 RMSE/mm |','|---|---:|---:|']
    for arm in cfg['arms']:
        if not all((OUT/'mean'/f'{arm}_{s}'/'complete.json').exists() for s in cfg['seeds']):continue
        scores=[]
        for seed in cfg['seeds']:
            a=arrays(arm,seed);ix=np.array([k.endswith('_0.2') for k in a['layouts']]);w=np.ones((1,len(a['origins'])))
            scores.append([float(macro(a['errors'][ix,...,h],a['mask'][ix,...,h],w)[0]) for h in (0,6)])
        v=np.mean(scores,0);lines.append(f'| {arm} | {v[0]:.4f} | {v[1]:.4f} |')
    lines+=['','[最终选择](selection.json) · [概率比较与空间敏感性](probability_comparison.json) · [融合对照](fusion.json)',
            '', '阶段校正区间与淘汰原因见各阶段 selection.json。每项机制只执行两个种子；未重新调参重复训练。']
    (EVIDENCE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def publish():
    """Publish only this campaign's lightweight evidence, under standing authorization."""
    def git(*args):return subprocess.run(['git',*args],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()
    try:
        if git('diff','--cached','--name-only'):
            write(OUT/'publication.json',{'status':'DEFERRED','reason':'Existing staged changes; preserve user index'});return
        branch=git('branch','--show-current')
        if branch!='codex/data-compaction-20261127':
            write(OUT/'publication.json',{'status':'DEFERRED','reason':'Current branch changed'});return
        git('add','--',str(EVIDENCE.relative_to(ROOT)))
        if git('diff','--cached','--name-only'):git('commit','-m','research: archive completed Ground Field v2.2 development campaign')
        git('push','origin',branch);head=git('rev-parse','HEAD');remote=git('ls-remote','origin','refs/heads/'+branch).split()[0]
        write(OUT/'publication.json',{'status':'SYNCED' if head==remote else 'MISMATCH','head':head,'remote':remote})
    except subprocess.CalledProcessError as exc:
        write(OUT/'publication.json',{'status':'FAILED','returncode':exc.returncode,'local_results_preserved':True})
