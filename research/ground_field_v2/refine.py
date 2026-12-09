"""Registered development refinements. Existing pilot data and checkpoints stay immutable."""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from gnss_field.ground_field.data import FieldDataset,sha
from gnss_field.ground_field.model import GroundField,gaussian_nll
from gnss_field.ground_field.refinement import CalibratedField,transport,internal_split,draw_indices,climatology_features
from research.ground_field_v2.run import write,model as legacy_model,metrics,crps

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/ground_field_v2/refinement_v1'
DATA=ROOT/'artifacts/ground_field_v2/data_v1'
EVIDENCE=ROOT/'experiments/us/20261209_ground_field_v2_refinement'
ARMS={'original':dict(operator='point'), 'null':dict(operator='point',null_fallback_only=True),
      'point_local':dict(operator='point',null_fallback_only=True,radii_km=(50,100,200,400)),
      'latent_local':dict(operator='latent',null_fallback_only=True,radii_km=(50,100,200,400)),
      'point_physical':dict(operator='point',null_fallback_only=True,radii_km=(50,100,200,400),physical_height_m=2000.)}


def build(ds,arm,seed):
    torch.manual_seed(seed)
    anchors=legacy_model(ds,'latent').anchors.detach().clone()
    torch.manual_seed(seed)
    return GroundField(anchor_geometry=anchors,normalization=(float(ds.mean[0]),float(ds.std[0])),**ARMS[arm]).to(ds.device)


def prepare():
    if all((OUT/name).exists() for name in ('protocol.json','climatology.npy')) and (EVIDENCE/'climatology.json').exists():return
    OUT.mkdir(parents=True,exist_ok=True);EVIDENCE.mkdir(parents=True,exist_ok=True)
    ds=FieldDataset(DATA);split=internal_split(pd.read_csv(DATA/'split.csv'))
    cutoff=np.searchsorted(ds.hours,np.datetime64('2019-01-01','h').astype('i8'))
    values=np.array(ds.arrays['train'][:cutoff,split['fit'],0]);mean=float(np.nanmean(values));std=float(np.nanstd(values));del values
    start=int(np.datetime64('2019-01-01','h').astype('i8'));end=int(np.datetime64('2020-01-01','h').astype('i8'))-7
    origins=(start+np.linspace(0,364,180,dtype=int)*24+(np.arange(180)*5)%24).clip(max=end)
    protocol={'status':'AUTHORIZED_LOCAL_REFINEMENT','data_contract_sha256':sha(DATA/'contract.json'),'split':split,'normalization':{'mean':[mean],'std':[std]},'origins':origins.tolist(),'monitor_indices':np.linspace(0,179,48,dtype=int).tolist(),'mean_max_updates':12000,'mean_microbatches':2,'queries':64,'mean_eval_every':1000,'mean_patience':3,'mean_min_updates':4000,'mean_min_delta_mm':.05,'learning_rate':.0003,'warmup':250,'scale_updates':2000,'correlation_updates':2000,'calibration_cache_batches':256,'seeds':[17,42],'gpu_wall_hours_cap':2.5,'terminal_2020':False,'precision':'FP32; TF32 disabled','source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'src/gnss_field/ground_field').glob('*.py'))+[Path(__file__)]}}
    write(OUT/'protocol.json',protocol);write(EVIDENCE/'activation.json',protocol)
    # A source-only spatial seasonal/diurnal ridge baseline, fit to the mean-fit pool.
    rng=np.random.default_rng(20261209);hh=rng.integers(0,cutoff,120000);ss=rng.choice(split['fit'],120000);y=np.array(ds.arrays['train'][hh,ss,0]);ok=np.isfinite(y)
    x=climatology_features(ds.geometry['train'][ss[ok]],ds.hours[hh[ok]])
    ridge=10*np.eye(x.shape[1]);ridge[0,0]=1e-8;coef=np.linalg.solve(x.T@x+ridge,x.T@y[ok]);np.save(OUT/'climatology.npy',coef)
    write(EVIDENCE/'climatology.json',{'kind':'spatial seasonal-diurnal ridge','sampled_rows':120000,'valid_rows':int(ok.sum()),'ridge':10,'fit_role':'internal mean-fit stations,2016-2018','coefficients':coef.tolist()})
    print(json.dumps({'stage':'prepared','mean_fit_stations':len(split['fit']),'calibration_stations':len(split['calibration']),'origins':len(origins)}),flush=True)


def load():
    cfg=json.loads((OUT/'protocol.json').read_text());ds=FieldDataset(DATA,'cuda');ds.mean=np.array(cfg['normalization']['mean'],dtype='f4');ds.std=np.array(cfg['normalization']['std'],dtype='f4')
    return ds,cfg


def draw(ds,cfg,rng,role):
    c,q=draw_indices(cfg['split'],rng,ds.geometry['train_groups'],role,cfg['queries'])
    stop=int(np.datetime64('2019-01-01','h').astype('i8'))-7;issue=int(rng.integers(ds.hours[0]+167,stop+1))
    return ds.batch(issue,c,q),issue


def population(cfg,full=False):
    origins=np.asarray(cfg['origins']);origins=origins if full else origins[cfg['monitor_indices']]
    keys=list(cfg['split']['layouts']) if full else [f'{s}_0.2' for s in (20261210,20261211,20261212)]
    return origins,keys


def pairs(ds):
    i,j=np.triu_indices(len(ds.geometry['dev']),1);d=np.linalg.norm(ds.geometry['dev'][i,:2]-ds.geometry['dev'][j,:2],axis=1)*1000;bins=np.digitize(d,[50,150,300]);rng=np.random.default_rng(20261209);a=[];b=[];strata=[]
    for k in range(4):
        ix=np.flatnonzero(bins==k);ix=rng.choice(ix,min(128,len(ix)),replace=False);a.extend(i[ix]);b.extend(j[ix]);strata.extend([k]*len(ix))
    return np.array(a),np.array(b),np.array(strata)


def mean_evaluate(net,ds,cfg,full=False,save=None):
    net.eval();origins,keys=population(cfg,full);query=np.arange(len(ds.geometry['dev']));errors=[];masks=[];results={}
    with torch.no_grad():
        for key in keys:
            ee=[];mm=[]
            for issue in origins:
                obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],query,'dev');prediction=net(obs,req).mean
                if not torch.isfinite(prediction).all():raise FloatingPointError('Nonfinite prediction')
                ee.append(((prediction-y)*ds.std[0])[0].cpu().numpy());mm.append(mask[0].cpu().numpy())
            results[key]=metrics(ee,mm);errors.append(ee);masks.append(mm)
    score=float(np.mean([m[h]['station_macro_rmse_mm'] for m in results.values() for h in ('0','6')]))
    report={'score_h0_F6_macro_mm':score,'by_layout':results,'origins':len(origins),'layouts':len(keys),'scope':'2019 development; no2020'}
    if save:
        np.savez_compressed(save/'mean_evaluation.npz',errors=np.array(errors),mask=np.array(masks),origins=origins,layouts=np.array(keys));write(save/'mean_evaluation.json',report)
    return report


def checkpoint(net,opt,path,step,arm,seed,cfg,best,stale,rng):
    payload={'model':net.state_dict(),'optimizer':opt.state_dict(),'step':step,'arm':arm,'seed':seed,'architecture':ARMS[arm],'normalization':cfg['normalization'],'best':best,'stale':stale,'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
    torch.save(payload,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)


def mean_train(ds,cfg,arm,seed,ablation=False,deadline=float('inf')):
    folder=OUT/('ablation' if ablation else 'mean')/f'{arm}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    net=build(ds,arm,seed);opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=.01);rng=np.random.default_rng(seed);best=float('inf');stale=0;first=0;draws=0
    if (folder/'last.pt').exists():
        state=torch.load(folder/'last.pt',weights_only=True,map_location=ds.device);net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);first=state['step'];best=state['best'];stale=state['stale'];rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
    maximum=2000 if ablation else cfg['mean_max_updates'];accumulation=1 if ablation else cfg['mean_microbatches'];begin=time.monotonic();status='MAX_UPDATES';completed=first
    already_stopped=not ablation and first>=cfg['mean_min_updates'] and stale>=cfg['mean_patience']
    if already_stopped:status='EARLY_STOP'
    for step in range(first,first if already_stopped else maximum):
        if time.monotonic()>deadline:status='BUDGET_STOP';break
        lr=cfg['learning_rate']*min((step+1)/cfg['warmup'],1)*(.05+.95*.5*(1+math.cos(math.pi*step/maximum)))
        for group in opt.param_groups:group['lr']=lr
        net.train();opt.zero_grad(set_to_none=True);losses=[]
        while len(losses)<accumulation:
            batch,_=draw(ds,cfg,rng,'mean');draws+=1;obs,req,y,mask=batch
            if not mask.any():continue
            prediction=net(obs,req).mean;loss=(prediction[mask]-y[mask]).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Training loss')
            (loss/accumulation).backward();losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();completed=step+1
        record={'step':step+1,'mse':float(np.mean(losses)),'elapsed_seconds':time.monotonic()-begin,'lr':lr,'draws':draws}
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if (step+1)%250==0:print(json.dumps({'stage':'mean','arm':arm,'seed':seed,**record}),flush=True)
        if (step+1)%1000==0 or step+1==maximum:
            report=mean_evaluate(net,ds,cfg);score=report['score_h0_F6_macro_mm'];record={'step':step+1,**report}
            with (folder/'validation.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if score<best-cfg['mean_min_delta_mm']:
                best=score;stale=0;checkpoint(net,opt,folder/'best.pt',step+1,arm,seed,cfg,best,stale,rng)
            else:stale+=1
            checkpoint(net,opt,folder/'last.pt',step+1,arm,seed,cfg,best,stale,rng)
            print(json.dumps({'stage':'validation','arm':arm,'seed':seed,'step':step+1,'score':score,'best':best,'stale':stale}),flush=True)
            if not ablation and step+1>=cfg['mean_min_updates'] and stale>=cfg['mean_patience']:status='EARLY_STOP';break
    if status=='BUDGET_STOP':
        checkpoint(net,opt,folder/'last.pt',completed,arm,seed,cfg,best,stale,rng);return
    state=torch.load(folder/'best.pt',map_location=ds.device,weights_only=True);net.load_state_dict(state['model'])
    report=mean_evaluate(net,ds,cfg,full=not ablation,save=folder)
    write(folder/'complete.json',{'status':status,'updates':completed,'best_step':state['step'],'best_score':best,'seconds_this_session':time.monotonic()-begin,'best_checkpoint_sha256':sha(folder/'best.pt'),'evaluation':report})


def baseline_evaluate(ds,cfg):
    folder=OUT/'baselines';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    origins,keys=population(cfg,True);query=np.arange(len(ds.geometry['dev']));coef=np.load(OUT/'climatology.npy');allerrors={k:[] for k in ['idw','height_idw','climatology']};allmasks=[];reports={k:{} for k in allerrors}
    with torch.no_grad():
        for key in keys:
            ee={k:[] for k in allerrors};mm=[]
            for issue in origins:
                obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],query,'dev');geo=ds.geometry['dev'][:,None,:].repeat(7,axis=1);hh=np.broadcast_to(issue+np.arange(7),(len(query),7));clim=climatology_features(geo,hh)@coef
                pred={'idw':transport(obs,req,ds.mean[0],ds.std[0]),'height_idw':transport(obs,req,ds.mean[0],ds.std[0],2000.),'climatology':torch.as_tensor((clim-ds.mean[0])/ds.std[0],device=ds.device)[None]}
                for name,value in pred.items():ee[name].append(((value-y)*ds.std[0])[0].cpu().numpy())
                mm.append(mask[0].cpu().numpy())
            for name in allerrors:allerrors[name].append(ee[name]);reports[name][key]=metrics(ee[name],mm)
            allmasks.append(mm)
    np.savez_compressed(folder/'evaluation.npz',**{k:np.array(v) for k,v in allerrors.items()},mask=np.array(allmasks),origins=origins,layouts=np.array(keys));write(folder/'complete.json',reports)


def cached_calibration(net,ds,cfg,seed):
    rng=np.random.default_rng(seed+10000);cache=[];net.eval()
    with torch.no_grad():
        while len(cache)<cfg['calibration_cache_batches']:
            batch,_=draw(ds,cfg,rng,'calibration');obs,req,y,mask=batch
            if not mask.any():continue
            p=net(obs,req);cache.append((p.features.detach(),p.mean.flatten(1).detach(),y.flatten(1),mask.flatten(1)))
    return cache


def calibration_monitor(net,ds,cfg):
    query=np.arange(len(ds.geometry['dev']));origins,keys=population(cfg);cache=[]
    with torch.no_grad():
        for key in keys:
            for issue in origins[::2]:
                obs,req,y,mask=ds.batch(int(issue),cfg['split']['layouts'][key],query,'dev');p=net(obs,req);cache.append((p.features.detach(),p.mean.flatten(1).detach(),y.flatten(1),mask.flatten(1)))
    return cache


def calibration_score(net,cache,ds,correlation=False):
    losses=[];scores=[];a,b,strata=pairs(ds)
    with torch.no_grad():
        for features,mu,y,mask in cache:
            f,d=net.distribution(features);sigma=(f.square().sum(-1)+d.square()).sqrt();e=mu-y
            losses.append(float((.5*(e[mask]/sigma[mask]).square()+sigma[mask].log()).mean()))
            if correlation:
                err=e[0].reshape(-1,7)[:,6];v=mask[0].reshape(-1,7)[:,6];ff=f[0].reshape(-1,7,f.shape[-1])[:,6];dd=d[0].reshape(-1,7)[:,6];var=(ff[a]-ff[b]).square().sum(-1)+dd[a].square()+dd[b].square();z=(err[a]-err[b])/var.sqrt();score=var.sqrt()*(z*(2*torch.special.ndtr(z)-1)+2*torch.exp(-z*z/2)/math.sqrt(2*math.pi)-1/math.sqrt(math.pi));scores.append(torch.where(v[a]&v[b],score,torch.nan).cpu().numpy())
    if not correlation:return float(np.mean(losses))
    arr=np.stack(scores);count=np.isfinite(arr).sum(0);pairmean=np.nansum(arr,0)/np.maximum(count,1)
    return float(np.mean([pairmean[(strata==s)&(count>0)].mean() for s in range(4)]))


def calibrate(ds,cfg,arm,seed,deadline):
    folder=OUT/'calibration'/f'{arm}_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    if time.monotonic()>deadline:raise TimeoutError('Calibration budget exhausted before setup')
    base=build(ds,arm,seed);state=torch.load(OUT/'mean'/f'{arm}_{seed}'/'best.pt',map_location=ds.device,weights_only=True);base.load_state_dict(state['model']);base.eval()
    torch.manual_seed(seed+500);net=CalibratedField(base).to(ds.device);train=cached_calibration(base,ds,cfg,seed);validation=calibration_monitor(base,ds,cfg);rng=np.random.default_rng(seed+500);initial={k:v.detach().clone() for k,v in base.state_dict().items()};reports={}
    for stage in ('scale','correlation'):
        if stage=='correlation':net.freeze_scale();net.use_correlation=True
        module=net.scale if stage=='scale' else net.correlation;opt=torch.optim.AdamW(module.parameters(),lr=.0003,weight_decay=.01);best=calibration_score(net,validation,ds,stage=='correlation');beststate=copy.deepcopy(module.state_dict());beststep=0
        first=0;stagepath=folder/(stage+'.pt')
        if stagepath.exists():
            saved=torch.load(stagepath,map_location=ds.device,weights_only=True);module.load_state_dict(saved['last']);opt.load_state_dict(saved['optimizer']);first=saved['step'];beststate=saved['best'];best=saved['best_score'];beststep=saved['best_step'];rng.bit_generator.state=saved['numpy_rng']
        def save_stage(completed):
            temporary=stagepath.with_suffix('.tmp')
            torch.save({'last':module.state_dict(),'best':beststate,'optimizer':opt.state_dict(),'step':completed,'best_score':best,'best_step':beststep,'numpy_rng':rng.bit_generator.state},temporary);temporary.replace(stagepath)
        completed=first
        for step in range(first,cfg[stage+'_updates']):
            if time.monotonic()>deadline:
                save_stage(completed);raise TimeoutError('Calibration budget reached; stage checkpoint preserved')
            feat,mu,y,mask=train[int(rng.integers(len(train)))];f,d=net.distribution(feat);opt.zero_grad(set_to_none=True)
            sigma=(f.square().sum(-1)+d.square()).sqrt()
            loss=(.5*((y[mask]-mu[mask])/sigma[mask]).square()+sigma[mask].log()).mean() if stage=='scale' else gaussian_nll(mu,f,d,y,mask)
            if not torch.isfinite(loss):raise FloatingPointError('Calibration loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(module.parameters(),1,error_if_nonfinite=True);opt.step();completed=step+1
            if (step+1)%250==0:
                score=calibration_score(net,validation,ds,stage=='correlation')
                if score<best:best=score;beststate=copy.deepcopy(module.state_dict());beststep=step+1
                save_stage(completed)
                with (folder/'training.jsonl').open('a') as stream:stream.write(json.dumps({'stage':stage,'step':step+1,'loss':float(loss.detach()),'score':score,'best':best})+'\n')
                print(json.dumps({'stage':stage,'arm':arm,'seed':seed,'step':step+1,'score':score,'best':best}),flush=True)
        save_stage(completed);module.load_state_dict(beststate);reports[stage]={'best_step':beststep,'best_score':best,'updates':completed}
    assert all(torch.equal(v,initial[k]) for k,v in base.state_dict().items()),'Mean changed during calibration'
    torch.save({'model':net.state_dict(),'arm':arm,'seed':seed,'normalization':cfg['normalization'],'mean_best_step':state['step']},folder/'best.pt');write(folder/'complete.json',{'stages':reports,'mean_parameters_unchanged':True,'checkpoint_sha256':sha(folder/'best.pt')})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['prepare','ablate','mean','calibrate','baselines'],required=True);args=ap.parse_args();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prepare();ds,cfg=load()
    budget_path=OUT/'campaign_budget.json'
    if args.phase!='prepare' and not budget_path.exists():write(budget_path,{'started_unix':time.time(),'wall_hours_cap':cfg['gpu_wall_hours_cap']})
    remaining=cfg['gpu_wall_hours_cap']*3600
    if budget_path.exists():remaining-=time.time()-json.loads(budget_path.read_text())['started_unix']
    deadline=time.monotonic()+max(0,remaining)
    if args.phase=='ablate':
        for arm in ('original','null','point_local','point_physical'):mean_train(ds,cfg,arm,42,True,deadline)
    elif args.phase=='mean':
        for arm in ('point_local','latent_local','point_physical'):
            for seed in cfg['seeds']:
                mean_train(ds,cfg,arm,seed,False,deadline)
                if time.monotonic()>deadline:raise TimeoutError('Mean campaign budget reached')
    elif args.phase=='calibrate':
        for arm in ('point_local','latent_local','point_physical'):
            for seed in cfg['seeds']:calibrate(ds,cfg,arm,seed,deadline)
    elif args.phase=='baselines':baseline_evaluate(ds,cfg)


if __name__=='__main__':main()
