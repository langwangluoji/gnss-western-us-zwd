"""E0 throughput and bounded paired 2019-development pilots (no 2020 reader)."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from gnss_field.ground_field.data import FieldDataset,sha
from gnss_field.ground_field.model import GroundField,gaussian_nll
from gnss_field.ground_field.training import optimization_step,validate_activation,bounded_updates


def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def model(ds,operator):
    # Anchor geography is fixed independently of the requested query population.
    from tools.terrain_diffusion.data import static_geometry,STUDY
    from tools.terrain_diffusion.coast_features import load_coast,distance_to_coast
    import pandas as pd
    allgeo=np.concatenate([ds.geometry['train'],ds.geometry['dev']]);lo=allgeo[:,:2].min(0)*1e6;hi=allgeo[:,:2].max(0)*1e6
    grid=np.load(STUDY/'02_data/processed/gnss_field_server_v1/geometry.npz');nodes=[]
    for size in (8,4):
        yy,xx=np.meshgrid(np.linspace(lo[1],hi[1],size),np.linspace(lo[0],hi[0],size),indexing='ij');xy=np.c_[xx.ravel(),yy.ravel()]
        uv=(xy-grid['origin'])/25000-.5;ix=np.clip(np.rint(uv[:,0]).astype(int),0,grid['height'].shape[1]-1);iy=np.clip(np.rint(uv[:,1]).astype(int),0,grid['height'].shape[0]-1)
        frame=pd.DataFrame({'x':xy[:,0],'y':xy[:,1],'height':grid['height'][iy,ix]});st,_=static_geometry(frame)
        coast_source=Path(__file__).resolve().parents[2]/'research/engine/results/20261125_temporal_continuous_data/coast_source';lines,_=load_coast(coast_source)
        nodes.append(np.c_[st,distance_to_coast(xy/1000,lines)/500])
    return GroundField(operator=operator,anchor_geometry=np.concatenate(nodes)).to(ds.device)


def training_batch(ds,rng):
    n=len(ds.geometry['train']);groups=ds.geometry['train_groups'];fraction=float(rng.choice([.1,.2,.4]));order=rng.permutation(np.unique(groups));chosen=[];count=0
    for g in order:
        chosen.append(g);count+=int((groups==g).sum())
        if count>=round(n*fraction):break
    context=np.flatnonzero(np.isin(groups,chosen));pool=np.flatnonzero(~np.isin(groups,chosen));query=rng.choice(pool,min(32,len(pool)),replace=False)
    end=int(np.datetime64('2019-01-01','h').astype('i8'))-7
    issue=int(rng.integers(ds.hours[0]+167,end+1))
    return ds.batch(issue,context,query),issue


def benchmark(ds,out):
    net=model(ds,'latent');rng=np.random.default_rng(42);measurements=[]
    for density in (.1,.2,.4):
        groups=ds.geometry['train_groups'];chosen=np.unique(groups)[:round(len(np.unique(groups))*density)];c=np.flatnonzero(np.isin(groups,chosen));q=np.flatnonzero(~np.isin(groups,chosen))[:32]
        batch=ds.batch(int(ds.hours[0]+5000),c,q)
        times=[];torch.cuda.reset_peak_memory_stats()
        for j in range(6):
            torch.cuda.synchronize();start=time.perf_counter();net.zero_grad(set_to_none=True)
            p=net(batch[0],batch[1]);loss=(p.mean-batch[2]).square()[batch[3]].mean()+.1*gaussian_nll(p.mean.flatten(1),p.factor,p.diagonal_std,batch[2].flatten(1),batch[3].flatten(1));loss.backward();torch.cuda.synchronize()
            if j>=2:times.append(time.perf_counter()-start)
        measurements.append({'density':density,'context_stations':len(c),'seconds_per_forward_backward':float(np.median(times)),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
    obs,req,_,_=ds.batch(int(ds.hours[0]+5000),c,q)
    req.geometry=req.geometry.repeat(1,32,1)[:,:1000];req.keys=tuple('grid'+str(i) for i in range(1000))
    net.eval();torch.cuda.synchronize();clock=time.perf_counter()
    with torch.no_grad():prediction=net(obs,req)
    torch.cuda.synchronize();query_seconds=time.perf_counter()-clock;clock=time.perf_counter()
    with torch.no_grad():prediction.sample(32)
    torch.cuda.synchronize();sampling_seconds=time.perf_counter()-clock
    result={'latency_1000_queries_7_leads_seconds':query_seconds,'samples32_seconds':sampling_seconds,'device':torch.cuda.get_device_name(),'torch':torch.__version__,'precision':'FP32; TF32 disabled','parameters':sum(p.numel() for p in net.parameters()),'measurements':measurements,'optimizer_updates':0,'data_contract_sha256':sha(ds.path/'contract.json')};write(out/'benchmark.json',result);print(json.dumps(result),flush=True)


def crps(error,std):
    z=error/std
    return std*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))


def metrics(errors,masks):
    e=np.stack(errors);m=np.stack(masks);count=m.sum(0);sse=np.where(m,e*e,0).sum(0)
    station_rmse=np.sqrt(sse/np.maximum(count,1));out={}
    for lead in (0,6):
        valid=m[:,:,lead];values=e[:,:,lead][valid];active=count[:,lead]>0
        out[str(lead)]={'station_macro_rmse_mm':float(station_rmse[active,lead].mean()),'micro_rmse_mm':float(np.sqrt(np.mean(values**2))),'mae_mm':float(np.abs(values).mean()),'bias_mm':float(values.mean()),'p95_absolute_mm':float(np.quantile(np.abs(values),.95)),'valid_keys':int(valid.sum()),'stations':int(active.sum())}
    return out


def evaluate(net,ds,layouts,origins,deadline=float('inf')):
    net.eval();errors=[];masks=[];baseline=[];scores=[];cover=[];width=[];nlls=[];pair_scores=[[],[],[],[]];increment=[]
    q=np.arange(len(ds.geometry['dev']));c=np.array(layouts['20261210_0.2']);geom=ds.geometry['dev'];i,j=np.triu_indices(len(q),1);dist=np.linalg.norm(geom[i,:2]-geom[j,:2],axis=1)*1000;bins=np.digitize(dist,[50,150,300]);rng=np.random.default_rng(20261209);pairs=[]
    for k in range(4):
        ix=np.flatnonzero(bins==k);ix=rng.choice(ix,min(128,len(ix)),replace=False);pairs.append((i[ix],j[ix]))
    std=float(ds.std[0]);mean=float(ds.mean[0])
    with torch.no_grad():
        for issue in origins:
            if time.monotonic()>deadline:break
            obs,req,y,mask=ds.batch(int(issue),c,q,'dev');p=net(obs,req);m=mask[0].cpu().numpy();truth=y[0].cpu().numpy()*std+mean;mu=p.mean[0].cpu().numpy()*std+mean;f=p.factor[0].cpu().numpy().reshape(len(q),7,-1)*std;d=p.diagonal_std[0].cpu().numpy().reshape(len(q),7)*std;scale=np.sqrt((f*f).sum(-1)+d*d);err=mu-truth
            errors.append(err);masks.append(m);scores.extend(crps(err[m],scale[m]).tolist());cover.extend((np.abs(err[m])<=1.6448536*scale[m]).tolist());width.extend((2*1.6448536*scale[m]).tolist())
            nlls.append(float(gaussian_nll(p.mean.flatten(1),p.factor,p.diagonal_std,y.flatten(1),mask.flatten(1)))+math.log(std))
            pos=np.searchsorted(ds.hours,issue);raw=np.array(ds.arrays['train'][pos,c,0]);valid=np.isfinite(raw)
            distance=np.linalg.norm(geom[:,None,:2]-ds.geometry['train'][c][None,:,:2],axis=-1)*1000;w=1/np.maximum(distance,1)**2;w*=valid[None];base=(w@np.nan_to_num(raw))/np.maximum(w.sum(1),1e-12);base=np.where(w.sum(1)>0,base,mean);baseline.append(base[:,None]-truth)
            for k,(a,b) in enumerate(pairs):
                use=m[a,6]&m[b,6];var=((f[a,6]-f[b,6])**2).sum(-1)+d[a,6]**2+d[b,6]**2
                value=crps(err[a,6]-err[b,6],np.sqrt(var));pair_scores[k].append(np.where(use,value,np.nan))
            use=m[:,1:]&m[:,:-1];delta=err[:,1:]-err[:,:-1];v=((f[:,1:]-f[:,:-1])**2).sum(-1)+d[:,1:]**2+d[:,:-1]**2;increment.extend(crps(delta[use],np.sqrt(v[use])).tolist())
    strata=[];pair_counts=[]
    for name,x in zip(['0-50','50-150','150-300','>300'],pair_scores):
        a=np.stack(x);valid=np.isfinite(a).sum(0);scored=valid>0
        score=float((np.nansum(a,axis=0)[scored]/valid[scored]).mean()) if scored.any() else None
        strata.append(score);pair_counts.append({'distance_km':name,'registered_pairs':len(valid),'scored_pairs':int(scored.sum()),'zero_valid_pairs':int((~scored).sum()),'valid_pair_origins':int(valid.sum()),'crps_mm':score})
    return {'scope':'2019 development pilot, 48 uniformly spaced origins, fixed layout seed20261210 density20%; no terminal evaluation','model':metrics(errors,masks),'idw_origin_persistence':metrics(baseline,masks),'marginal_crps_mm':float(np.mean(scores)),'coverage90':float(np.mean(cover)),'interval90_width_mm':float(np.mean(width)),'nll_per_observed_coordinate_mm':float(np.mean(nlls)),'f6_pair_difference_crps_mm':float(np.mean([v for v in strata if v is not None])),'f6_pair_distance_strata':pair_counts,'hourly_increment_crps_mm':float(np.mean(increment)),'origins':len(errors),'evaluation_complete':len(errors)==len(origins)}


def run(ds,out,activation,operator,seed,deadline):
    validate_activation(activation);out.mkdir(parents=True,exist_ok=True)
    if (out/'last.pt').exists():raise FileExistsError('Existing pilot checkpoint; use a new run directory')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=model(ds,operator);optimizer=torch.optim.AdamW(net.parameters(),lr=activation['optimizer']['lr'],weight_decay=.01)
    layout=json.loads((ds.path/'layouts.json').read_text());begin=int(np.datetime64('2019-01-01','h').astype('i8'));end=int(np.datetime64('2020-01-01','h').astype('i8'))-7;origins=np.linspace(begin,end,48,dtype='i8')
    write(out/'run_config.json',{'operator':operator,'seed':seed,'activation':activation,'normalization':{'mean':ds.mean.tolist(),'std':ds.std.tolist()},'data_contract_sha256':sha(ds.path/'contract.json'),'evaluation_origins':origins.tolist(),'code_sha256':{p.name:sha(p) for p in Path(__file__).resolve().parents[2].joinpath('src/gnss_field/ground_field').glob('*.py')}})
    start=time.monotonic();completed=0;torch.cuda.reset_peak_memory_stats();records=[]
    seconds=min(activation['gpu_hours']*3600/activation['candidate_limit'],max(0,deadline-time.monotonic()-60))
    for record in bounded_updates(net,optimizer,lambda:training_batch(ds,rng),activation['updates'],activation['warmup'],activation['loss_weights']['nll'],seconds):
        completed=record['step'];step=completed-1;records.append(record)
        with (out/'training.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
        if (step+1)%50==0:print(json.dumps({'operator':operator,'seed':seed,**record}),flush=True)
        if (step+1)%200==0:
            torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),'step':completed,'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
    torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),'step':completed,'rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
    training_seconds=time.monotonic()-start;report=evaluate(net,ds,layout,origins,deadline)
    report.update(status='COMPLETED' if completed==activation['updates'] else 'BUDGET_STOP',updates=completed,training_seconds=training_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),parameters_allocated=sum(p.numel() for p in net.parameters()),parameters_with_gradient=sum(p.numel() for p in net.parameters() if p.grad is not None),first50_mse=float(np.mean([r['mse'] for r in records[:50]])),last50_mse=float(np.mean([r['mse'] for r in records[-50:]])),checkpoint_sha256=sha(out/'last.pt'))
    write(out/'metrics.json',report);print(json.dumps({'stage':'completed','operator':operator,'seed':seed,'metrics':report}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--benchmark',action='store_true');ap.add_argument('--activation',type=Path);a=ap.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.out.mkdir(parents=True,exist_ok=True)
    contract=json.loads((a.data/'contract.json').read_text());assert not contract['terminal_2020_read'] and contract['test_sources_opened']==0
    for name,digest in contract['files'].items():
        if sha(a.data/name)!=digest:raise ValueError('Dataset hash mismatch: '+name)
    ds=FieldDataset(a.data,'cuda')
    if a.benchmark:benchmark(ds,a.out)
    else:
        activation=json.loads(a.activation.read_text(encoding='utf-8-sig'));validate_activation(activation)
        deadline=time.monotonic()+activation['gpu_hours']*3600
        for operator in ('point','latent'):
            for seed in (17,42):
                if time.monotonic()>deadline-60:raise TimeoutError('Local task budget exhausted; no further runs launched')
                run(ds,a.out/(operator+'_'+str(seed)),activation,operator,seed,deadline)
