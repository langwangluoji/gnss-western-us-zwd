"""Internally selected probability heads; finite context-only latent generator."""
import copy
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from gnss_field.ground_field.model import gaussian_nll
from gnss_field.ground_field.refinement import CalibratedField,draw_indices
from gnss_field.ground_field.v25_generation import LatentGenerator,keyed_draws,energy_score,ensemble_crps
from gnss_field.ground_field.statistics import calendar_block_weights
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.v25_run import ROOT,BASE,OUT,EVIDENCE
from research.ground_field_v2.refine import population


def atomic_npz(path,values):
    path=Path(path);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**values);tmp.replace(path)


def check_fingerprint(path,value):
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=value:
        raise ValueError('Probability artifact fingerprint mismatch; preserve existing evidence')
    engine.write(path,value)


def select_steps(changes,output_tolerance,score_tolerance):
    for steps in sorted(changes):
        if changes[steps][0]<=output_tolerance and changes[steps][1]<=score_tolerance:return steps
    return None


def probability_gate(seed_deltas,ci,center_ci,protection_upper,coverage,negative,rmse_delta,numerical):
    return bool(all(x<0 for x in seed_deltas) and ci[1]<0 and center_ci[1]<0 and
                max(protection_upper)<.05 and .87<=coverage<=.93 and negative<.001 and rmse_delta<=.1 and numerical)


def restore_mean(ds,cfg,winner,root,seed):
    local=copy.deepcopy(cfg)
    if winner=='hybrid':local['arms']['hybrid']={'operator':'hybrid'}
    base=engine.build(ds,local,winner,seed)
    state=torch.load(root/'mean'/f'{winner}_{seed}'/'best.pt',map_location=ds.device,weights_only=True)
    base.load_state_dict(state['model'],strict=True);base.eval()
    for p in base.parameters():p.requires_grad_(False)
    return base


def context_identity(issue,context):
    ordered=np.asarray(sorted(context),dtype='<i8')
    return f'{int(issue)}:'+hashlib.sha256(ordered.tobytes()).hexdigest()


def record(base,ds,issue,context,query,role):
    with torch.no_grad():
        obs,req,y,mask=ds.batch(int(issue),context,query,role)
        pred=base(obs,req);encoded=base.station_history(obs)
        memory=base.memory(encoded[:,:,-1],obs.station_mask,obs.geometry)[0]
        if getattr(base,'st4_enabled',False):memory=memory+base.st4_memory(obs,encoded)
        ctx=memory.mean(1)
    return {'features':pred.features.detach(),'mu':pred.mean.flatten(1).detach(),'y':y.flatten(1),
            'mask':mask.flatten(1),'context':ctx.detach(),'keys':req.keys,'leads':req.leads.tolist(),
            'condition':context_identity(issue,context),'query':np.asarray(query)}


def calibration_cache(base,ds,cfg,seed,role,count):
    rng=np.random.default_rng(seed+(10000 if role=='fit' else 20000))
    split=copy.deepcopy(cfg['split']);split['calibration']=cfg['internal_calibration'][role]
    result=[];stop=int(np.datetime64('2019-01-01','h').astype('i8'))-7
    attempts=0
    while len(result)<count:
        attempts+=1
        if attempts>count*20:raise RuntimeError('Insufficient valid internal calibration batches')
        c,q=draw_indices(split,rng,ds.geometry['train_groups'],role='calibration',queries=64)
        issue=int(rng.integers(ds.hours[0]+167,stop+1))
        row=record(base,ds,issue,c,q,'train')
        if row['mask'].any():result.append(row)
    return result


def save_state(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def optimize_head(net,train,valid,cfg,folder,stage):
    module=getattr(net,stage);parameters=list(module.parameters());opt=torch.optim.AdamW(parameters,lr=.001)
    updates=cfg['probability_protocol'][stage+'_updates'];path=folder/(stage+'.pt')
    first=0;best=float('inf');best_state=None;best_step=0
    if path.exists():
        saved=torch.load(path,weights_only=True,map_location=train[0]['y'].device)
        module.load_state_dict(saved['last']);opt.load_state_dict(saved['optimizer']);first=saved['step']
        best=saved['best'];best_step=saved['best_step'];best_state=saved['best_state']
    def loss(row):
        f,d=net.distribution(row['features'])
        return gaussian_nll(row['mu'],f,d,row['y'],row['mask'])
    for step in range(first,updates):
        row=train[step%len(train)];opt.zero_grad();value=loss(row)
        if not torch.isfinite(value):raise FloatingPointError('Calibration loss')
        value.backward();torch.nn.utils.clip_grad_norm_(parameters,1,error_if_nonfinite=True);opt.step()
        if (step+1)%250==0 or step+1==updates:
            with torch.no_grad():score=float(torch.stack([loss(row) for row in valid]).mean())
            if score<best:best=score;best_step=step+1;best_state=copy.deepcopy(module.state_dict())
            save_state(path,{'last':module.state_dict(),'best_state':best_state,'optimizer':opt.state_dict(),'step':step+1,'best':best,'best_step':best_step})
            print(json.dumps({'stage':stage,'step':step+1,'internal_validation_nll':score}),flush=True)
    module.load_state_dict(best_state)
    return {'updates':updates,'best_step':best_step,'internal_validation_nll':best}


def prepare_distribution(net,rows):
    with torch.no_grad():
        for row in rows:
            f,d=net.distribution(row['features']);row['f']=f[0].detach();row['d']=d[0].detach()


def generate(row,gen,z,e,steps=4,center=None):
    latent=gen(z,row['context'],steps)
    if center is not None:latent=latent-center
    return row['mu'][0]+latent@row['f'].T+row['d']*e


def optimize_generator(gen,train,valid,cfg,folder,seed):
    p=cfg['probability_protocol'];opt=torch.optim.AdamW(gen.parameters(),lr=p['learning_rate'])
    path=folder/'generator.pt';first=0;best=float('inf');stale=0;best_state=None;best_step=0
    torch.manual_seed(seed+30000)
    if path.exists():
        saved=torch.load(path,weights_only=True,map_location=train[0]['y'].device)
        gen.load_state_dict(saved['last']);opt.load_state_dict(saved['optimizer']);first=saved['step'];best=saved['best']
        stale=saved['stale'];best_state=saved['best_state'];best_step=saved['best_step']
        torch.set_rng_state(saved['rng'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    def score(row,k,step=None):
        if step is None:z,e=keyed_draws(k,64,row['keys'],row['leads'],seed,row['condition'],row['y'].device,'validation')
        else:
            z=torch.randn(k,64,device=row['y'].device);e=torch.randn(k,row['mu'].shape[-1],device=z.device)
        x=generate(row,gen,z,e,p['ode_steps'])
        return energy_score(x,row['y'][0],row['mask'][0])
    for step in range(first,p['generator_updates']):
        if first>=p['generator_min_updates'] and stale>=p['patience']:break
        row=train[step%len(train)];opt.zero_grad();loss=score(row,p['train_members'],step)
        if not torch.isfinite(loss):raise FloatingPointError('Generator loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(gen.parameters(),1,error_if_nonfinite=True);opt.step()
        if (step+1)%p['eval_every']==0 or step+1==p['generator_updates']:
            with torch.no_grad():value=float(torch.stack([score(row,p['eval_members']) for row in valid]).mean())
            improved=value<best
            if improved:best=value;best_state=copy.deepcopy(gen.state_dict());best_step=step+1
            stale=0 if improved or step+1<p['generator_min_updates'] else stale+1
            save_state(path,{'last':gen.state_dict(),'best_state':best_state,'optimizer':opt.state_dict(),'step':step+1,
                'best':best,'best_step':best_step,'stale':stale,'rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state() if torch.cuda.is_available() else torch.get_rng_state()})
            print(json.dumps({'stage':'generator','step':step+1,'internal_validation_ES':value,'stale':stale}),flush=True)
            if step+1>=p['generator_min_updates'] and stale>=p['patience']:break
    gen.load_state_dict(best_state)
    return {'best_step':best_step,'internal_validation_ES_normalized':best,'only_selection':'2016-2018 internal selection stations'}


def negative_rates(samples_mm,truth_mm,mask):
    rates=(samples_mm<0).float().mean(0)
    dry=torch.where(mask&(truth_mm<20),rates,float('nan'))
    return rates,dry


@torch.no_grad()
def center_estimate(row,gen,seed,counts,steps,std,details=False):
    # Control variate E[z]=0; disjoint stream from ensemble scoring.
    maximum=max(counts);z,_=keyed_draws(maximum,gen.rank,[],[],seed,row['condition'],row['y'].device,'mean')
    residual=gen(z,row['context'],steps)-z
    means=[residual[:n].mean(0) for n in counts]
    changes=[float(((b-a)@row['f'].T).abs().max()*std) for a,b in zip(means[:-1],means[1:])]
    change=changes[-1]
    if details:
        centered=residual-residual.mean(0)
        cov=centered.T@centered/(maximum-1)
        se=torch.einsum('nr,rs,ns->n',row['f'],cov,row['f']).clamp_min(0).sqrt()/math.sqrt(maximum)*std
        return {'mean':means[-1],'previous_mean':means[-2],'doubling_counts':counts[1:],'doubling_max_mm':changes,
                'last_change_mm':change,'max_standard_error_mm':float(se.max())}
    return means[-1],change


def numerical_checks(gen,valid,ds,cfg,seed):
    p=cfg['probability_protocol'];rows=[];worst={n:[0.,0.] for n in (2,4,8)}
    with torch.no_grad():
        for row in valid[:8]:
            z,e=keyed_draws(64,64,row['keys'],row['leads'],seed,row['condition'],ds.device,'numerical')
            outputs={n:generate(row,gen,z,e,n) for n in p['ode_check_steps']}
            changes={str(n):float((outputs[n]-outputs[16]).abs().max()*ds.std[0]) for n in (2,4,8)}
            scores={n:energy_score(x,row['y'][0],row['mask'][0]) for n,x in outputs.items()}
            score_changes={str(n):float(abs(scores[n]-scores[16])*ds.std[0]) for n in (2,4,8)}
            for n in worst:worst[n]=[max(worst[n][0],changes[str(n)]),max(worst[n][1],score_changes[str(n)])]
            rows.append({'ode_max_delta_mm':changes,'ode_ES_delta_mm':score_changes})
        selected=select_steps(worst,p['mean_tolerance_mm'],p['score_tolerance_mm'])
        steps=selected or 16
        for row,report in zip(valid[:8],rows):
            _,delta=center_estimate(row,gen,seed,p['mean_samples'],steps,float(ds.std[0]))
            report['center_last_doubling_max_mm']=delta
    passed=selected is not None and all(r['center_last_doubling_max_mm']<=p['mean_tolerance_mm'] for r in rows)
    return {'passed':passed,'selected_steps':steps,'ode_converged':selected is not None,'rows':rows,
        'scope':'Internal selection chooses smallest 2/4/8 stable relative to16; if none,16 is descriptive only and candidate rejected'}


def continuity_scan(net,gen,base,ds,cfg,seed,steps):
    from gnss_field.ground_field.model import ForecastRequest
    issue=int(cfg['origins'][0]);context=cfg['split']['layouts']['20261210_0.2']
    obs,_,_,_=ds.batch(issue,context,[0],'dev')
    stations=obs.geometry[0,obs.station_mask[0]].cpu().numpy()
    a,b=np.triu_indices(len(stations),1);distance=np.linalg.norm(stations[a,:2]-stations[b,:2],axis=-1)
    distance[distance==0]=np.inf
    k=int(np.argmin(distance));left,right=stations[a[k]],stations[b[k]]
    direction=(right[:2]-left[:2])/distance[k];mid=(left+right)/2
    with torch.no_grad():
        encoded=base.station_history(obs);memory=base.memory(encoded[:,:,-1],obs.station_mask,obs.geometry)[0]
        if getattr(base,'st4_enabled',False):memory=memory+base.st4_memory(obs,encoded)
        z,_=keyed_draws(64,64,[],[],seed,context_identity(issue,context),ds.device,'continuity')
        latent=gen(z,memory.mean(1),steps);rows=[]
        for eps_m in (100.,1.,.01):
            geo=np.stack([mid.copy(),mid.copy()]);geo[0,:2]-=direction*eps_m/1e6;geo[1,:2]+=direction*eps_m/1e6
            req=ForecastRequest(torch.as_tensor(geo[None],device=ds.device),torch.tensor([0.,6.],device=ds.device),('left','right'))
            pred=base(obs,req);f,_=net.distribution(pred.features)
            smooth=(pred.mean.flatten(1)+latent@f[0].T).reshape(64,2,2)*float(ds.std[0])
            rows.append({'offset_m':eps_m,'mean_gap_mm':float((pred.mean[:,0]-pred.mean[:,1]).abs().max()*ds.std[0]),
                         'smooth_sample_max_gap_mm':float((smooth[:,0]-smooth[:,1]).abs().max())})
    jump=rows[-1]['smooth_sample_max_gap_mm']>.001 and rows[-1]['smooth_sample_max_gap_mm']>.1*rows[-2]['smooth_sample_max_gap_mm']
    return {'rows':rows,'suspected_boundary_jump':jump,'nearest_station_height_difference_m':float(abs(left[2]-right[2])*3000),
            'scope':'fixed-context closest-station Voronoi boundary; no nugget; numerical diagnostic, not proof of global continuity. Existing nearest-station gate may be discontinuous.'}


def evaluate_probability(net,gen,base,ds,cfg,seed,folder,steps=4):
    from research.ground_field_v2.v24_evaluate import development_units
    modes=['diagonal','rank64','generated','centered','shifted'];origins,layouts=population(cfg,True)
    q=np.arange(len(ds.geometry['dev']));a,b=np.triu_indices(len(q),1)
    distance=np.linalg.norm(ds.geometry['dev'][a,:2]-ds.geometry['dev'][b,:2],axis=-1)*1000
    keep=(distance>0)&(distance<=150);a=a[keep];b=b[keep]
    units=development_units(ds);group_ids=np.unique(units)
    fields=['energy','pair','increment','marginal','coverage','width','negative','dry_negative','mean_error','mask','group_energy']
    collected={mode:{key:[] for key in fields} for mode in modes};center_error=[];center_curves=[];center_se=[];center_previous=[];std=float(ds.std[0]);mean=float(ds.mean[0])
    with torch.no_grad():
        for li,key in enumerate(layouts):
            layout={mode:{field:[] for field in fields} for mode in modes};deltas=[];curves=[];ses=[];previous=[]
            for issue in origins:
                row=record(base,ds,int(issue),cfg['split']['layouts'][key],q,'dev');prepare_distribution(net,[row])
                z,e=keyed_draws(64,64,row['keys'],row['leads'],seed,row['condition'],ds.device)
                integration=center_estimate(row,gen,seed,cfg['probability_protocol']['mean_samples'],steps,std,details=True)
                m=integration['mean'];deltas.append(integration['last_change_mm']);curves.append(integration['doubling_max_mm']);ses.append(integration['max_standard_error_mm'])
                f,d=row['f'],row['d'];mu=row['mu'][0];y=row['y'][0];valid=row['mask'][0];sig=(f.square().sum(-1)+d.square()).sqrt()
                latent=gen(z,row['context'],steps);shift=m@f.T
                outputs={'diagonal':mu+sig*e,'rank64':mu+z@f.T+d*e,
                         'generated':mu+latent@f.T+d*e,'centered':mu+(latent-m)@f.T+d*e,'shifted':mu+shift+z@f.T+d*e}
                previous.append(float(energy_score(mu+(latent-integration['previous_mean'])@f.T+d*e,y,valid)*std))
                analytic_means={'diagonal':mu,'rank64':mu,'centered':mu,'generated':mu+shift,'shifted':mu+shift}
                for mode,x in outputs.items():
                    h=x.reshape(64,len(q),7);truth=y.reshape(len(q),7);mask=valid.reshape(len(q),7)
                    cr=ensemble_crps(x,y).reshape(len(q),7)*std
                    pair=ensemble_crps(h[:,a,6]-h[:,b,6],truth[a,6]-truth[b,6])*std
                    pair=torch.where(mask[a,6]&mask[b,6],pair,float('nan'))
                    inc=ensemble_crps(h[:,:,1:]-h[:,:,:-1],truth[:,1:]-truth[:,:-1])*std
                    inc=torch.where(mask[:,1:]&mask[:,:-1],inc,float('nan'))
                    lower,upper=torch.quantile(h,torch.tensor([.05,.95],device=ds.device),dim=0)
                    masked=lambda t:torch.where(mask,t,float('nan')).cpu().numpy()
                    negative,dry_negative=negative_rates(h*std+mean,truth*std+mean,mask)
                    ge=[]
                    for group in group_ids:
                        g=torch.as_tensor(np.repeat(units==group,7),device=ds.device)&valid
                        ge.append(float(energy_score(x,y,g)*std) if g.any() else float('nan'))
                    rowout={'energy':float(energy_score(x,y,valid)*std),'pair':pair.cpu().numpy(),'increment':inc.cpu().numpy(),
                        'marginal':masked(cr),'coverage':masked(((truth>=lower)&(truth<=upper)).float()),
                        'width':masked((upper-lower)*std),'negative':negative.cpu().numpy(),'dry_negative':dry_negative.cpu().numpy(),
                        'mean_error':masked((analytic_means[mode]-y).reshape(len(q),7)*std),
                        'mask':mask.cpu().numpy(),'group_energy':ge}
                    for field in fields:layout[mode][field].append(rowout[field])
            for mode in modes:
                for field in fields:collected[mode][field].append(layout[mode][field])
            center_error.append(deltas)
            center_curves.append(curves);center_se.append(ses);center_previous.append(previous)
            print(json.dumps({'stage':'probability_evaluation','seed':seed,'layout':key,'completed':li+1}),flush=True)
    payload={mode+'_'+field:np.asarray(collected[mode][field]) for mode in modes for field in fields}
    payload.update(origins=origins,layouts=np.array(layouts),center_error_mm=np.asarray(center_error),center_doubling_max_mm=np.asarray(center_curves),
        center_max_standard_error_mm=np.asarray(center_se),center_previous_energy=np.asarray(center_previous),group_ids=group_ids,pair_a=a,pair_b=b)
    atomic_npz(folder/'evaluation.npz',payload)
    report={mode:{field:float(np.nanmean(payload[mode+'_'+field])) for field in ['energy','pair','increment','marginal','coverage','width','negative']} for mode in modes}
    report['scope']='2019 development; 64 iid members; approximate mean via independent control-variate integration; group_energy is group-local ES, not full-field spatial bootstrap'
    report['ode_steps']=steps
    report['negative_denominator']='all predicted coordinates, including coordinates without observed labels'
    report['dry_negative_denominator']='observed target ZWD <20mm only'
    engine.write(folder/'evaluation.json',report);engine.write(EVIDENCE/'probability'/f'seed{seed}.json',report)


def compare_probability(ds,cfg,checks):
    data=[]
    for seed in cfg['seeds']:
        with np.load(OUT/'probability'/f'seed{seed}'/'evaluation.npz') as z:data.append(dict(z))
    origins=data[0]['origins'];ix=np.array([str(k).endswith('_0.2') for k in data[0]['layouts']])
    weights=np.r_[np.ones((1,len(origins))),calendar_block_weights(origins,2000,7,20261210)]
    def time_scores(values):
        if values.ndim>2:values=np.nanmean(values,axis=tuple(range(2,values.ndim)))
        valid=np.isfinite(values);v=np.nan_to_num(values)
        return np.einsum('lo,ro->r',v,weights)/np.maximum(np.einsum('lo,ro->r',valid.astype(float),weights),1)
    contrasts={}
    for mode in ('generated','centered','shifted'):
        contrasts[mode]={}
        for metric in ('energy','pair','increment','marginal'):
            changes=[time_scores(d[mode+'_'+metric][ix])-time_scores(d['rank64_'+metric][ix]) for d in data]
            avg=np.mean(changes,0)
            contrasts[mode][metric]={'delta_mm':float(avg[0]),'seed_delta_mm':[float(x[0]) for x in changes],'time_ci95_mm':np.quantile(avg[1:],[.025,.975]).tolist()}
    g=contrasts['generated'];coverage=float(np.mean([np.nanmean(d['generated_coverage'][ix]) for d in data]))
    negative=float(np.mean([np.nanmean(d['generated_negative']) for d in data]))
    def macro_error(x):
        valid=np.isfinite(x);count=valid.sum(1)
        mse=np.where(valid,x*x,0).sum(1)/np.maximum(count,1)
        return float(np.sqrt(mse)[count>0].mean())
    rmse_delta=float(np.mean([macro_error(d['generated_mean_error'][ix])-macro_error(d['rank64_mean_error'][ix]) for d in data]))
    numerical=all(x['passed'] for x in checks) and all(float(np.max(d['center_error_mm']))<=.02 for d in data)
    previous_changes=[time_scores(d['center_previous_energy'][ix])-time_scores(d['rank64_energy'][ix]) for d in data]
    previous_ci=np.quantile(np.mean(previous_changes,0)[1:],[.025,.975]).tolist()
    center_es_change=float(np.mean([np.mean(d['center_previous_energy'][ix]-d['centered_energy'][ix]) for d in data]))
    numerical=numerical and previous_ci[1]<0 and abs(center_es_change)<=cfg['probability_protocol']['score_tolerance_mm']
    passed=probability_gate(g['energy']['seed_delta_mm'],g['energy']['time_ci95_mm'],contrasts['centered']['energy']['time_ci95_mm'],
        [g[m]['time_ci95_mm'][1] for m in ('pair','increment','marginal')],coverage,negative,rmse_delta,numerical)
    result={'generated_passed':passed,'selected_distribution':'latent_generator' if passed else 'rank64',
            'contrasts':contrasts,'coverage90':coverage,'negative_probability':negative,'ensemble_mean_macro_rmse_delta_mm':rmse_delta,
            'numerical_passed':numerical,'scope':'2019 development; paired calendar-block intervals; no claims of blind test or full-field spatial ES significance'}
    result['center_previous_ci95_mm']=previous_ci;result['center_ES_last_doubling_delta_mm']=center_es_change
    result['by_density']={}
    for density in (.1,.2,.4):
        keep=np.array([str(k).endswith('_'+str(density)) for k in data[0]['layouts']])
        result['by_density'][str(density)]={}
        for mode in ('diagonal','rank64','generated','centered','shifted'):
            row={}
            for metric in ('energy','pair','increment','marginal','coverage','width','negative','dry_negative'):
                pieces=[d[mode+'_'+metric][keep] for d in data];count=sum(int(np.isfinite(x).sum()) for x in pieces)
                row[metric]=float(sum(np.nansum(x) for x in pieces)/count) if count else None
                if metric=='dry_negative':row['dry_coordinate_count_across_seeds']=count
            result['by_density'][str(density)][mode]=row
    engine.write(EVIDENCE/'probability_selection.json',result);return result


def stress_diagnostic(ds,cfg,status):
    from gnss_field.ground_field.v22 import hole_context
    from research.ground_field_v2.v24_evaluate import mean_stats
    origins,_=population(cfg,True);panel=np.linspace(0,len(origins)-1,12,dtype=int)
    q=np.arange(len(ds.geometry['dev']));base_context=np.asarray(cfg['split']['layouts']['20261210_0.2'])
    centres=np.random.default_rng(20261210).choice(q,size=len(panel),replace=False)
    report={'scope':'12 predefined origins,one20%layout,fixed centre per origin,150km hole; paired diagnostic only','centre_query_indices':centres.tolist(),'seeds':{}}
    for seed in cfg['seeds']:
        models={'v24_hybrid':restore_mean(ds,cfg,'hybrid',BASE,seed)}
        for arm in cfg['arms']:
            if (OUT/'mean'/f'{arm}_{seed}'/'complete.json').exists():models[arm]=restore_mean(ds,cfg,arm,OUT,seed)
        errors={k:[] for k in models};masks=[];fallbacks=0
        with torch.no_grad():
            for j,oi in enumerate(panel):
                c,fallback=hole_context(base_context,ds.geometry['train'],ds.geometry['dev'][centres[[j]]],150.)
                fallbacks+=int(fallback);obs,req,y,mask=ds.batch(int(origins[oi]),c,q,'dev');masks.append(mask[0].cpu().numpy())
                for k,net in models.items():errors[k].append(((net(obs,req).mean-y)*float(ds.std[0]))[0].cpu().numpy())
        report['seeds'][str(seed)]={k:{str(h):mean_stats(np.asarray(e)[None,...,h],np.asarray(masks)[None,...,h]) for h in (0,6)} for k,e in errors.items()}
        report['seeds'][str(seed)]['empty_hole_fallbacks']=fallbacks
        del models;torch.cuda.empty_cache()
    engine.write(EVIDENCE/'diagnostics/fixed_hole150.json',report)


def run_probability(ds,cfg,status):
    if (EVIDENCE/'completion.json').exists():return
    checks=[];status.update(status='RUNNING',stage='probability')
    engine.write(OUT/'campaign_status.json',status)
    for seed in cfg['seeds']:
        folder=OUT/'probability'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
        dependencies={str(p.relative_to(ROOT)):engine.sha(p) for p in [Path(__file__),ROOT/'src/gnss_field/ground_field/v25_generation.py',
            ROOT/'src/gnss_field/ground_field/refinement.py',Path(status['winner_root'])/'mean'/f"{status['winner']}_{seed}"/'best.pt']}
        check_fingerprint(folder/'dependencies.json',{'source_and_mean_hashes':dependencies,'seed':seed,
            'probability_protocol':cfg['probability_protocol'],'internal_calibration':cfg['internal_calibration'],
            'normalization':cfg['normalization'],'origins':cfg['origins'],'layouts':cfg['split']['layouts']})
        base=restore_mean(ds,cfg,status['winner'],Path(status['winner_root']),seed)
        torch.manual_seed(seed+500);net=CalibratedField(base,rank=64).to(ds.device)
        train=calibration_cache(base,ds,cfg,seed,'fit',256);valid=calibration_cache(base,ds,cfg,seed,'selection',64)
        reports={'scale':optimize_head(net,train,valid,cfg,folder,'scale')};net.freeze_scale();net.use_correlation=True
        reports['correlation']=optimize_head(net,train,valid,cfg,folder,'correlation')
        check_fingerprint(folder/'generator_dependencies.json',{'scale_sha256':engine.sha(folder/'scale.pt'),
            'correlation_sha256':engine.sha(folder/'correlation.pt'),'dependencies_sha256':engine.sha(folder/'dependencies.json')})
        for p in net.parameters():p.requires_grad_(False)
        prepare_distribution(net,train);prepare_distribution(net,valid)
        torch.manual_seed(seed+30000);gen=LatentGenerator().to(ds.device)
        reports['generator']=optimize_generator(gen,train,valid,cfg,folder,seed)
        check=numerical_checks(gen,valid,ds,cfg,seed);checks.append(check);reports['numerical']=check
        reports['continuity']=continuity_scan(net,gen,base,ds,cfg,seed,check['selected_steps'])
        # This is a diagnostic of the inherited backbone, not another development tuning gate.
        engine.write(EVIDENCE/'probability'/f'training_{seed}.json',reports)
        check_fingerprint(folder/'evaluation_dependencies.json',{'generator_sha256':engine.sha(folder/'generator.pt'),
            'generator_dependencies_sha256':engine.sha(folder/'generator_dependencies.json'),'selected_steps':check['selected_steps'],
            'members':64,'mean_samples':cfg['probability_protocol']['mean_samples']})
        engine.write(EVIDENCE/'probability'/f'dependencies_{seed}.json',json.loads((folder/'dependencies.json').read_text(encoding='utf8')))
        if (folder/'evaluation.npz').exists():
            try:
                with np.load(folder/'evaluation.npz') as archive:
                    if archive['generated_energy'].shape!=(len(cfg['split']['layouts']),len(cfg['origins'])):raise ValueError('Incomplete shape')
                    if 'center_previous_energy' not in archive:raise ValueError('Incomplete fields')
                receipt=folder/'evaluation_hash.json'
                if receipt.exists() and json.loads(receipt.read_text())['sha256']!=engine.sha(folder/'evaluation.npz'):raise ValueError('Evaluation digest mismatch')
            except (ValueError,OSError,KeyError,EOFError):
                (folder/'evaluation.npz').replace(folder/f'evaluation_corrupt_{time.time_ns()}.npz')
        if not (folder/'evaluation.npz').exists():evaluate_probability(net,gen,base,ds,cfg,seed,folder,check['selected_steps'])
        else:
            with np.load(folder/'evaluation.npz') as archive:
                if 'generated_energy' not in archive:raise ValueError('Incomplete probability evaluation')
        engine.write(folder/'evaluation_hash.json',{'sha256':engine.sha(folder/'evaluation.npz')})
        del net,base,gen,train,valid;torch.cuda.empty_cache()
    result=compare_probability(ds,cfg,checks)
    from research.ground_field_v2 import v24_evaluate as audit,v22_evaluate as old_ev
    old_ev.OUT=Path(status['winner_root']);audit.EVIDENCE=EVIDENCE
    diagnostic_cfg=copy.deepcopy(cfg);diagnostic_cfg['arms']['hybrid']={'operator':'hybrid'}
    status['stage']='diagnostics';engine.write(OUT/'campaign_status.json',status)
    audit.diagnostics(ds,diagnostic_cfg,status['winner'])
    stress_diagnostic(ds,cfg,status)
    hashes={str(p.relative_to(ROOT)):engine.sha(p) for p in OUT.rglob('*.pt')}
    for seed in cfg['seeds']:
        source=Path(status['winner_root'])/'mean'/f"{status['winner']}_{seed}"/'best.pt';hashes[str(source.relative_to(ROOT))]=engine.sha(source)
    engine.write(EVIDENCE/'checkpoint_hashes.json',hashes)
    lines=['# v2.5 开发实验结果','','均值选择：`'+status['winner']+'`。概率选择：`'+result['selected_distribution']+'`。',
           '', '范围：2019 开发集，180 起点、9 布局、双种子；2020 和 222 测试站未读取。',
           '', '| 密度 | h0 站宏 RMSE (mm) | F6 站宏 RMSE (mm) |','|---|---:|---:|']
    from research.ground_field_v2.refine_evaluate import macro
    evaluations=[]
    for seed in cfg['seeds']:
        with np.load(Path(status['winner_root'])/'mean'/f"{status['winner']}_{seed}"/'mean_evaluation.npz') as f:evaluations.append(dict(f))
    for density in (.1,.2,.4):
        values=[]
        for d in evaluations:
            keep=np.array([str(k).endswith('_'+str(density)) for k in d['layouts']])
            values.append([float(macro(d['errors'][keep,...,h],d['mask'][keep,...,h],np.ones((1,len(d['origins']))))[0]) for h in (0,6)])
        score=np.mean(values,0);lines.append(f'| {density:.0%} | {score[0]:.4f} | {score[1]:.4f} |')
    lines+=['','概率候选晋级：'+str(result['generated_passed'])+'。完整门槛、置信区间和数值检查见 probability_selection.json 与 probability/。',
            '生成候选未通过时保留 Rank-64 作为既定联合基线，不将其称为所有概率评分最优。',
            'T/P 结果属于 ERA5 辅助历史回放信息条件；若均值选择为 hybrid，则本轮保留纯 ZWD 基线。']
    (EVIDENCE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    status.update(status='COMPLETE',stage='archived',finished_unix=time.time(),probability_selection=result['selected_distribution'])
    engine.write(OUT/'campaign_status.json',status);engine.write(EVIDENCE/'completion.json',status)
    publish_results()


def publish_results():
    # Only lightweight, explicitly named evidence is published.
    git=str(Path.home()/'.agents/tools/mingit/cmd/git.exe')
    try:
        branch=subprocess.check_output([git,'branch','--show-current'],cwd=ROOT,text=True).strip()
        if branch!='codex/data-compaction-20261127':raise RuntimeError('Publication branch changed; preserve results and retry on expected branch')
        names=['completion.json','mean_selection.json','selection_tp.json','selection_tp_st4.json','probability_selection.json','checkpoint_hashes.json','REPORT.md']
        paths=[EVIDENCE/name for name in names if (EVIDENCE/name).exists()]
        for subdir in ('mean','probability','diagnostics'):paths.extend(sorted((EVIDENCE/subdir).glob('*.json')))
        allowed=[str(p.relative_to(ROOT)) for p in paths]
        if allowed:
            subprocess.run([git,'add','--',*allowed],cwd=ROOT,check=True)
            changed=subprocess.run([git,'diff','--cached','--quiet','--',*allowed],cwd=ROOT)
            if changed.returncode==1:subprocess.run([git,'commit','--only','-m','results: archive finite v2.5 development comparison','--',*allowed],cwd=ROOT,check=True)
        subprocess.run([git,'push','origin','codex/data-compaction-20261127'],cwd=ROOT,check=True)
        local=subprocess.check_output([git,'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        remote=subprocess.check_output([git,'ls-remote','origin','refs/heads/codex/data-compaction-20261127'],cwd=ROOT,text=True).split()[0]
        if local!=remote:raise RuntimeError('Remote commit differs')
        engine.write(OUT/'sync_status.json',{'status':'SYNCED','commit':local})
    except Exception as exc:engine.write(OUT/'sync_status.json',{'status':'FAILED','error':repr(exc)})
