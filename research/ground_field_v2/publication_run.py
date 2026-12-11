"""Authorized finite package1 campaign; terminal scoring gated by remote freeze."""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import xgboost as xgb
from gnss_field.ground_field.data import sha
from gnss_field.ground_field.v22 import hole_context
from research.ground_field_v2.v22_run import write,ROOT
from research.ground_field_v2.publication_baselines import make_features,feature_names,guard_context,trend_features,correlation,kriging_operator,BASE_FEATURES,CHANNEL_FEATURES
from research.ground_field_v2.rolling import point_metrics

OUT=ROOT/'artifacts/ground_field_v2/publication_package1'
EVIDENCE=ROOT/'experiments/us/20261212_publication_package1'
DATA=ROOT/'artifacts/ground_field_v2/data_v1'
V4=ROOT/'artifacts/ground_field_v2/refinement_v4_backbone'
V5=ROOT/'artifacts/ground_field_v2/refinement_v5_meteo_st_gen'
GIT=str(Path.home()/'.agents/tools/mingit/cmd/git.exe')


def publish(paths,main=False):
    names=[str(p.relative_to(ROOT)) for p in paths]
    branch=subprocess.check_output([GIT,'branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='codex/data-compaction-20261127':raise RuntimeError('Unexpected publication branch')
    subprocess.run([GIT,'add','--',*names],cwd=ROOT,check=True)
    rc=subprocess.run([GIT,'diff','--cached','--quiet','--',*names],cwd=ROOT).returncode
    if rc==1:subprocess.run([GIT,'commit','--only','-m','results: publication package1 progress','--',*names],cwd=ROOT,check=True)
    elif rc!=0:raise RuntimeError('Git diff failed')
    subprocess.run([GIT,'push','origin',branch],cwd=ROOT,check=True)
    head=subprocess.check_output([GIT,'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output([GIT,'ls-remote','origin','refs/heads/'+branch],cwd=ROOT,text=True).split()[0]
    if head!=remote:raise RuntimeError('Remote hash mismatch')
    if main:
        subprocess.run([GIT,'fetch','origin','main'],cwd=ROOT,check=True)
        subprocess.run([GIT,'merge-base','--is-ancestor','origin/main','HEAD'],cwd=ROOT,check=True)
        subprocess.run([GIT,'push','origin',branch+':main'],cwd=ROOT,check=True)
        assert subprocess.check_output([GIT,'ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True).split()[0]==head
    return head


def status(stage,**kw):
    write(OUT/'status.json',dict(status='RUNNING',stage=stage,pid=os.getpid(),updated_unix=time.time(),**kw))
    print(json.dumps(dict(stage=stage,**kw)),flush=True)


def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


class Development:
    def __init__(self):
        self.cfg=json.loads((V5/'protocol.json').read_text(encoding='utf8'))
        self.hours=np.load(DATA/'hours.npy');self.train=np.load(DATA/'train.npy',mmap_mode='r');self.dev=np.load(DATA/'dev.npy',mmap_mode='r')
        with np.load(DATA/'geometry.npz') as z:self.geo=dict(z)
        self.fit=np.asarray(self.cfg['split']['fit']);self.cal=np.asarray(self.cfg['split']['calibration']);self.layouts=self.cfg['split']['layouts']
        self.primary=[k for k in self.layouts if k.endswith('_0.2')];self.origins=np.asarray(self.cfg['origins'])
        assert len(self.fit)==908 and len(self.cal)==120 and len(self.origins)==180
        assert all(set(c)<=set(self.fit) for c in self.layouts.values())
        frame=pd.read_csv(DATA/'split.csv').set_index('station')
        fit_groups=set(frame.loc[self.geo['train_ids'][self.fit],'physical_group'])
        for ids in (self.geo['train_ids'][self.cal],self.geo['dev_ids'],self.geo['test_ids']):
            if fit_groups.intersection(frame.loc[ids,'physical_group']):raise ValueError('Cross-role physical group overlap')
        self.training_origins=np.linspace(self.hours[0]+167,np.datetime64('2019-01-01','h').astype('i8')-7,1096,dtype='i8')

    def labels(self,issue,indices,role='train'):
        if role=='train' and issue+6>=np.datetime64('2019-01-01','h').astype('i8'):raise ValueError('Training year boundary')
        array=self.train if role=='train' else self.dev;pos=int(issue-self.hours[0])
        return np.asarray(array[pos+np.arange(7)][:,indices,0]).T


def contract_manifest(ds):
    paths=[DATA/x for x in ('train.npy','dev.npy','hours.npy','geometry.npz','split.csv','contract.json')]
    paths += [V4/f'samples_{seed}.npz' for seed in (17,42)]+[V5/'protocol.json',EVIDENCE/'CONTRACT.md',EVIDENCE/'data_roles.csv']
    source=list(Path(__file__).parent.glob('publication_*.py'))+[Path(__file__).with_name(x) for x in ('rolling.py','rolling_report.py','rolling_probability.py','v22_run.py')]
    source+=list((ROOT/'src/gnss_field/ground_field').glob('*.py'))
    paths += list((ROOT/'artifacts/ground_field_v2/rolling_audit_2020').glob('*/complete.json'))
    paths += [ROOT/'experiments/us/20261211_ground_field_v2_final_e5_rolling'/x for x in ('summary.json','E5_FREEZE_MANIFEST.json','data_receipt.json')]
    paths += [ROOT/'artifacts/ground_field_v2/data_terminal_2020_zeroretrain/ready.json']
    ready=json.loads(paths[-1].read_text(encoding='utf8'));receipt=json.loads(paths[-2].read_text(encoding='utf8'))
    if ready['files']!=receipt['files']:raise ValueError('Original terminal data receipt changed')
    old=json.loads((ROOT/'experiments/us/20261211_ground_field_v2_final_e5_rolling/E5_FREEZE_MANIFEST.json').read_text(encoding='utf8'))
    for filename in ('geometry.npz','split.csv','hours.npy'):
        path=DATA/filename
        if sha(path)!=old['data_hashes'][str(path.relative_to(ROOT))]:raise ValueError('Original evaluation cohort changed')
    assert old['fit']==ds.fit.tolist() and old['layouts']==ds.layouts and old['warmup_origins']==6 and old['target_leads']==list(range(7))
    vendor=list((OUT/'vendor').glob('*.m'))+[OUT/'vendor/gpt3_1.grd']
    missing=[str(p) for p in paths+vendor if not p.exists()]
    if missing:raise FileNotFoundError(missing)
    result={'scope':'package1 only; user approved2026-12-12','fit':ds.fit.tolist(),'calibration':ds.cal.tolist(),
            'layouts':ds.layouts,'dev_origins':ds.origins.tolist(),'training_microbatches':4096,'seeds':[17,42],
            'xgb_depths':[4,8],'leads':list(range(7)),'feature_names':feature_names(),
            'files':{str(p.relative_to(ROOT)):sha(p) for p in paths+source+vendor},
            'runtime':{'numpy':np.__version__,'xgboost':xgb.__version__,'xgboost_build':xgb.build_info()},
            'gpt3_source':'https://vmf.geo.tuwien.ac.at/codes/','terminal_policy':'No new baseline2020 reader before remote-verified FREEZE_2020.json'}
    return result


def check_manifest(manifest):
    for name,digest in manifest['files'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Contract source changed:'+name)


def cache_features(ds,manifest,seed=None):
    label='dev_primary' if seed is None else f'train_{seed}';folder=OUT/'features'/label;folder.mkdir(parents=True,exist_ok=True)
    token=identity(manifest);done=folder/'complete.json'
    if done.exists():
        saved=json.loads(done.read_text())
        if saved['identity']!=token:raise ValueError('Feature identity changed')
        for name,digest in saved['files'].items():
            if sha(folder/name)!=digest:raise ValueError('Feature file corruption')
        return np.load(folder/'x.npy',mmap_mode='r'),np.load(folder/'y.npy',mmap_mode='r')
    if seed is not None:
        with np.load(V4/f'samples_{seed}.npz') as z:schedule=dict(z)
        selected=np.linspace(0,len(schedule['issues'])-1,4096,dtype=int);batches=len(selected);rows=batches*64
    else:batches=len(ds.primary)*len(ds.origins);rows=batches*len(ds.geo['dev'])
    def memory(name,shape):
        p=folder/(name+'.npy');return np.load(p,mmap_mode='r+') if p.exists() else np.lib.format.open_memmap(p,mode='w+',shape=shape,dtype='f4')
    x=memory('x',(rows,len(feature_names())));y=memory('y',(rows,7));progress=folder/'progress.json';first=0
    if progress.exists():
        saved=json.loads(progress.read_text());assert saved['identity']==token;first=saved['completed_batches']
    for i in range(first,batches):
        if seed is not None:
            ix=selected[i];issue=int(schedule['issues'][ix]);context=np.flatnonzero(schedule['context'][ix]);query=schedule['query'][ix]
            guard_context(context,query,ds.geo['train_groups'],ds.fit)
            if schedule['hole_apply'][ix]:context,_=hole_context(context,ds.geo['train'],ds.geo['train'][query[[schedule['hole_query'][ix]]]],100)
            role='train';qgeo=ds.geo['train'][query]
        else:
            key=ds.primary[i//len(ds.origins)];issue=int(ds.origins[i%len(ds.origins)]);context=np.asarray(ds.layouts[key]);query=np.arange(len(ds.geo['dev']));qgeo=ds.geo['dev'];role='dev'
        pos=int(issue-ds.hours[0]);sl=slice(i*len(query),(i+1)*len(query))
        x[sl]=make_features(ds.train,pos,context,ds.geo['train'],qgeo,issue);y[sl]=ds.labels(issue,query,role)
        if (i+1)%64==0 or i+1==batches:
            x.flush();y.flush();write(progress,{'identity':token,'completed_batches':i+1,'batches':batches});status('features',population=label,done=i+1,total=batches)
    write(done,{'identity':token,'files':{name:sha(folder/name) for name in ('x.npy','y.npy')},'rows':rows})
    return x,y


def train_trees(ds,manifest):
    vx,vy=cache_features(ds,manifest);nq=len(ds.geo['dev']);scores={}
    for seed in (17,42):
        tx,ty=cache_features(ds,manifest,seed)
        for variant in ('zwd','tp'):
            features=BASE_FEATURES+CHANNEL_FEATURES if variant=='zwd' else len(feature_names())
            for depth in (4,8):
                key=f'{variant}_d{depth}_{seed}';folder=OUT/'trees'/key;folder.mkdir(parents=True,exist_ok=True);ls=[]
                for h in range(7):
                    path=folder/f'h{h}.ubj';receipt=folder/f'h{h}.json'
                    if receipt.exists():
                        r=json.loads(receipt.read_text());assert r['identity']==identity(manifest) and sha(path)==r['sha256'];ls.append(r['macro_rmse_mm']);continue
                    status('fit_xgboost',model=key,lead=h)
                    valid=np.isfinite(ty[:,h]);vm=np.isfinite(vy[:,h]);model=xgb.XGBRegressor(max_depth=depth,learning_rate=.05,n_estimators=1500,early_stopping_rounds=75,
                        min_child_weight=20,subsample=.8,colsample_bytree=.9,reg_lambda=10,tree_method='hist',max_bin=256,device='cuda',n_jobs=4,random_state=seed,objective='reg:squarederror',eval_metric='rmse')
                    model.fit(np.asarray(tx[valid,:features]),np.asarray(ty[valid,h]),eval_set=[(np.asarray(vx[vm,:features]),np.asarray(vy[vm,h]))],verbose=False)
                    # Save only selected boosting rounds; later inference cannot accidentally use patience tail.
                    booster=model.get_booster()[:model.best_iteration+1];booster.set_param({'device':'cpu','nthread':4})
                    prediction=booster.inplace_predict(np.asarray(vx[:,:features]));error=(prediction-vy[:,h]).reshape(len(ds.primary),len(ds.origins),nq)
                    score=float(np.mean([point_metrics(e)['rmse_macro_mm'] for e in error]));booster.save_model(path)
                    r={'identity':identity(manifest),'best_rounds':model.best_iteration+1,'macro_rmse_mm':score,'sha256':sha(path),'rows':int(valid.sum())};write(receipt,r);ls.append(score)
                scores[key]=ls
    chosen={}
    for variant in ('zwd','tp'):
        s={d:float(np.mean([scores[f'{variant}_d{d}_{seed}'] for seed in (17,42)])) for d in (4,8)}
        chosen[variant]=4 if s[4]<=s[8]+.01 else 8
    result={'scores_by_lead':scores,'selected_depth':chosen,'criterion':'mean station macro RMSE over3layouts,7leads,2seeds; depth4 tie within.01mm'}
    write(EVIDENCE/'tree_selection.json',result);return result


def kriging_prediction(ds,issue,context,query_geo,parameters,beta,cache=None):
    pos=int(issue-ds.hours[0]);context=np.asarray(context);values=np.asarray(ds.train[pos,context,0],dtype='f8');valid=np.isfinite(values)
    selected=context[valid];sg=ds.geo['train'][selected];key=tuple(selected.tolist())
    if cache is not None and key in cache:w,cov=cache[key];cache.move_to_end(key)
    else:
        w,cov=kriging_operator(sg[:,:2]*1000,query_geo[:,:2]*1000,parameters)
        if cache is not None:
            cache[key]=(w,cov)
            if len(cache)>32:cache.popitem(last=False)
    residual=values[valid]-trend_features(sg,issue)@beta
    return trend_features(query_geo,issue)@beta+w@residual,cov


def fit_kriging(ds,manifest):
    path=OUT/'kriging.json'
    if path.exists():
        result=json.loads(path.read_text());assert result['identity']==identity(manifest);return result
    fit=ds.fit;g=ds.geo['train'][fit];hours=ds.training_origins;idx=hours-ds.hours[0]
    y=np.asarray(ds.train[idx][:,fit,0],dtype='f8');x=trend_features(g[None],hours[:,None]);valid=np.isfinite(y)
    beta=np.linalg.lstsq(x[valid],y[valid],rcond=None)[0];residual=y-x@beta
    a,b=np.triu_indices(len(g),1);rng=np.random.default_rng(20261212);take=rng.choice(len(a),min(10000,len(a)),replace=False);a=a[take];b=b[take]
    distance=np.linalg.norm(g[a,:2]-g[b,:2],axis=1)*1000
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);gamma=.5*np.nanmean((residual[:,a]-residual[:,b])**2,axis=0)
    good=np.isfinite(gamma)&(distance>0);distance=distance[good];gamma=gamma[good];variance=max(1,float(np.nanvar(residual)))
    candidates={};scores={}
    for family in ('exponential','matern32'):
        def loss(z):
            sill,length,nugget=np.exp(z);p={'family':family,'range_km':length}
            return np.log1p(nugget+sill*(1-correlation(distance,p)))-np.log1p(gamma)
        fit_result=least_squares(loss,np.log([variance,200,max(.1,variance*.01)]),bounds=(np.log([.001,25,1e-5]),np.log([1e7,1500,1e6])),loss='soft_l1',max_nfev=300)
        if not fit_result.success:raise RuntimeError('Covariance optimizer failed:'+family)
        sill,length,nugget=np.exp(fit_result.x);p={'family':family,'sill':float(sill),'range_km':float(length),'nugget':float(nugget)}
        rows=[]
        for key in ds.primary:
            cache=OrderedDict();errors=[]
            for issue in ds.origins:
                mu,cov=kriging_prediction(ds,int(issue),ds.layouts[key],ds.geo['dev'],p,beta,cache)
                truth=ds.labels(int(issue),np.arange(len(ds.geo['dev'])),'dev')[:,0];errors.append(mu-truth)
            rows.append(point_metrics(errors)['rmse_macro_mm'])
        candidates[family]=p;scores[family]=float(np.mean(rows));status('kriging_development',family=family,score=scores[family])
    family='exponential' if scores['exponential']<=scores['matern32']+.01 else 'matern32';p=candidates[family]
    origins=np.linspace(hours[0],hours[-1],180,dtype='i8');total=0.;count=0
    for key in ds.primary:
        cache=OrderedDict()
        for issue in origins:
            mu,cov=kriging_prediction(ds,int(issue),ds.layouts[key],ds.geo['train'][ds.cal],p,beta,cache)
            truth=ds.labels(int(issue),ds.cal)[:,0];v=np.isfinite(truth)
            total+=float(np.sum((mu[v]-truth[v])**2/np.diag(cov)[v]));count+=int(v.sum())
    scale=total/count
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid calibration scale')
    result={'identity':identity(manifest),'beta':beta.tolist(),'candidates':candidates,'dev_h0_macro_mm':scores,'selected':p,'covariance_scale':scale,'calibration_count':count,'calibration_origins':origins.tolist()}
    write(path,result);write(EVIDENCE/'kriging_selection.json',result);return result


def freeze_terminal(manifest,tree,kriging):
    paths=[OUT/'kriging.json']
    for variant,depth in tree['selected_depth'].items():
        paths.extend(OUT/'trees'/f'{variant}_d{depth}_{seed}'/f'h{h}.ubj' for seed in (17,42) for h in range(7))
    frozen={'contract_identity':identity(manifest),'contract_manifest':manifest,'selected_depth':tree['selected_depth'],
        'models':{str(p.relative_to(ROOT)):sha(p) for p in paths},'kriging':kriging,'scope':'package1 frozen supplementary2020 evaluation; no2020 model selection'}
    path=EVIDENCE/'FREEZE_2020.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=frozen:raise ValueError('Preserve existing freeze')
    write(path,frozen);commit=publish([p for p in EVIDENCE.iterdir() if p.is_file()])
    write(OUT/'freeze_publication.json',{'commit':commit,'freeze_sha256':sha(path),'remote_verified':True});return frozen


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);ds=Development();manifest=contract_manifest(ds)
    if args.preflight_only:
        from research.ground_field_v2.publication_evaluate import preflight
        preflight(ds,manifest);return
    gate=json.loads((EVIDENCE/'verification.json').read_text(encoding='utf8'))
    if not gate['passed'] or gate['identity']!=identity(manifest):raise ValueError('Verification gate')
    write(EVIDENCE/'activation.json',manifest);publish([EVIDENCE/'activation.json'])
    try:
        status('fitting');tree=train_trees(ds,manifest);kriging=fit_kriging(ds,manifest);check_manifest(manifest)
        from research.ground_field_v2.publication_evaluate import evaluate_selected_development
        evaluate_selected_development(ds,tree['selected_depth'],kriging)
        frozen=freeze_terminal(manifest,tree,kriging)
        from research.ground_field_v2.publication_evaluate import evaluate_terminal
        evaluate_terminal(ds,frozen)
        check_manifest(manifest);publish([p for p in EVIDENCE.rglob('*') if p.is_file()],main=True)
        write(OUT/'status.json',{'status':'COMPLETE','stage':'archived','finished_unix':time.time()})
    except BaseException as exc:
        write(OUT/'status.json',{'status':'STOPPED','error':repr(exc),'updated_unix':time.time()});raise


if __name__=='__main__':
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'campaign.lock').open('a+b') as lock,threadpool_limits(limits=4):
        if lock.tell()==0:lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:main()
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
