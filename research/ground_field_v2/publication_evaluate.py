"""Frozen package1 predictions and matched annual reporting."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import ndtri
from gnss_field.ground_field.data import sha
from research.ground_field_v2.publication_baselines import make_features,feature_names,BASE_FEATURES,CHANNEL_FEATURES
from research.ground_field_v2.publication_gpt3 import GPT3
from research.ground_field_v2.publication_run import ROOT,OUT,EVIDENCE,DATA,GIT,identity,check_manifest,kriging_prediction,status
from research.ground_field_v2.v22_run import write
from research.ground_field_v2.rolling import year_hours,target_aligned,point_metrics,gaussian_crps,daily_statistics
from research.ground_field_v2.rolling_probability import pair_panel
from research.ground_field_v2.rolling_report import clean,block_weights,paired_intervals

TREE_NAMES=[f'xgb_{variant}_{seed}' for variant in ('zwd','tp') for seed in (17,42)]
NAMES=TREE_NAMES+['kriging_h','gpt3']


def grid_model():
    grid=np.loadtxt(OUT/'vendor/gpt3_1.grd',skiprows=1)
    expected_lat=89.5-np.repeat(np.arange(180),360);expected_lon=np.tile(np.arange(360)+.5,180)
    np.testing.assert_allclose(grid[:,0],expected_lat);np.testing.assert_allclose(grid[:,1]%360,expected_lon)
    return GPT3(grid)


def load_trees(selected):
    trees={}
    for variant,depth in selected.items():
        for seed in (17,42):
            models=[]
            for h in range(7):
                model=xgb.Booster();model.load_model(OUT/'trees'/f'{variant}_d{depth}_{seed}'/f'h{h}.ubj');model.set_param({'device':'cpu','nthread':4});models.append(model)
            trees[f'xgb_{variant}_{seed}']=models
    return trees


def tree_predictions(trees,features,q):
    result={}
    for name,models in trees.items():
        columns=BASE_FEATURES+CHANNEL_FEATURES if '_zwd_' in name else len(feature_names())
        x=np.ascontiguousarray(features[:,:columns])
        result[name]=np.stack([model.inplace_predict(x) for model in models],-1).reshape(-1,q,7)
    return result


def station_frame(role):
    f=pd.read_csv(DATA/'split.csv');return f[f.role==role].reset_index(drop=True)


def gpt_predictions(gpt,origins,frame):
    unique,inv=np.unique((np.asarray(origins)[:,None]+np.arange(7)).ravel(),return_inverse=True)
    values=gpt.predict(unique,frame.lat.to_numpy(),frame.lon.to_numpy(),frame.height.to_numpy())
    return values[inv].reshape(len(origins),7,len(frame)).transpose(0,2,1).astype('f4')


def evaluate_selected_development(ds,selected,kriging):
    path=EVIDENCE/'development_selected.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))['identity']!=kriging['identity']:raise ValueError('Development cache identity mismatch')
        return
    trees=load_trees(selected);gpt=grid_model();q=len(ds.geo['dev']);frame=station_frame('dev');report={}
    for key,context in ds.layouts.items():
        x=np.concatenate([make_features(ds.train,int(t-ds.hours[0]),context,ds.geo['train'],ds.geo['dev'],int(t)) for t in ds.origins])
        predictions=tree_predictions(trees,x,q);predictions['gpt3']=gpt_predictions(gpt,ds.origins,frame)
        cache=OrderedDict();kr=[]
        for t in ds.origins:
            mu,cov=kriging_prediction(ds,int(t),context,ds.geo['dev'],kriging['selected'],np.asarray(kriging['beta']),cache);kr.append(np.broadcast_to(mu[:,None],(q,7)))
        predictions['kriging_h']=np.asarray(kr);truth=np.stack([ds.labels(int(t),np.arange(q),'dev') for t in ds.origins])
        report[key]={name:{str(h):point_metrics(mu[:,:,h]-truth[:,:,h]) for h in range(7)} for name,mu in predictions.items()}
        status('selected_development',layout=key)
    write(path,clean({'identity':kriging['identity'],'origins':180,'layouts':report,'scope':'2019 development diagnostic; selection already fixed from primary panel'}))


def validate_terminal_gate(frozen):
    check_manifest(frozen['contract_manifest'])
    for name,digest in frozen['models'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Selected frozen model changed')
    receipt=json.loads((OUT/'freeze_publication.json').read_text())
    if not receipt['remote_verified'] or receipt['freeze_sha256']!=sha(EVIDENCE/'FREEZE_2020.json'):raise PermissionError('Terminal freeze publication not verified')
    if json.loads((EVIDENCE/'FREEZE_2020.json').read_text(encoding='utf8'))!=frozen:raise PermissionError('Terminal freeze differs')
    commit=receipt.get('commit','')
    if not re.fullmatch('[0-9a-f]{40}',commit):raise PermissionError('Invalid frozen commit')
    relative=(EVIDENCE/'FREEZE_2020.json').relative_to(ROOT).as_posix()
    blob=subprocess.check_output([GIT,'show',commit+':'+relative],cwd=ROOT)
    if hashlib.sha256(blob).hexdigest()!=receipt['freeze_sha256']:raise PermissionError('Frozen Git blob differs')
    subprocess.run([GIT,'fetch','origin','codex/data-compaction-20261127'],cwd=ROOT,check=True)
    subprocess.run([GIT,'merge-base','--is-ancestor',commit,'FETCH_HEAD'],cwd=ROOT,check=True)


def terminal_data(ds,frozen):
    validate_terminal_gate(frozen)
    terminal=ROOT/'artifacts/ground_field_v2/data_terminal_2020_zeroretrain';ready=json.loads((terminal/'ready.json').read_text())
    for name,digest in ready['files'].items():
        if sha(terminal/name)!=digest:raise ValueError('Terminal input cache changed')
    ds.hours=np.load(terminal/'hours.npy');ds.train=np.load(terminal/'train.npy',mmap_mode='r')
    target=np.load(terminal/'test_2020_targets.npy',mmap_mode='r')
    assert len(ds.hours)==43848 and target.shape==(8784,222,1) and np.all(np.diff(ds.hours)==1)
    return np.asarray(target[:,:,0])


def forecast_layout(ds,frozen,trees,gpt,key):
    n=8784;q=len(ds.geo['test']);origins=np.arange(year_hours(2020)[0]-6,year_hours(2020)[-1]+1)
    folder=OUT/'evaluation2020'/key;folder.mkdir(parents=True,exist_ok=True);token=identity(frozen)
    ident=folder/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!={'identity':token}:raise ValueError('Annual identity mismatch')
    write(ident,{'identity':token});done=folder/'complete.json'
    if done.exists():
        r=json.loads(done.read_text())
        for name,digest in r['files'].items():
            if sha(folder/name)!=digest:raise ValueError('Annual file hash mismatch')
        return
    a,b,strata=pair_panel(ds.geo['test']);p=len(a)
    specs={name:(n+6,q,7) for name in NAMES};specs.update(kriging_variance=(n+6,q),kriging_pair_variance=(n+6,p),kriging_condition_count=(n+6,))
    arrays={}
    for name,shape in specs.items():
        file=folder/(name+'.npy');arrays[name]=np.load(file,mmap_mode='r+') if file.exists() else np.lib.format.open_memmap(file,mode='w+',dtype='f4',shape=shape)
        if arrays[name].shape!=shape:raise ValueError('Annual shape changed')
    progress=folder/'progress.json';first=json.loads(progress.read_text())['completed_origins'] if progress.exists() else 0
    context=ds.layouts[key];parameters=frozen['kriging'];beta=np.asarray(parameters['beta']);cache=OrderedDict();frame=station_frame('test');started=time.monotonic()
    sample_indices=set(np.linspace(6,len(origins)-1,12,dtype=int).tolist())
    for start in range(first,len(origins),168):
        end=min(start+168,len(origins));times=origins[start:end]
        features=np.concatenate([make_features(ds.train,int(t-ds.hours[0]),context,ds.geo['train'],ds.geo['test'],int(t)) for t in times])
        for name,mu in tree_predictions(trees,features,q).items():arrays[name][start:end]=mu
        arrays['gpt3'][start:end]=gpt_predictions(gpt,times,frame)
        for i,t in enumerate(times,start):
            mu,cov=kriging_prediction(ds,int(t),context,ds.geo['test'],parameters['selected'],beta,cache);cov=cov*parameters['covariance_scale']
            arrays['kriging_condition_count'][i]=np.isfinite(ds.train[int(t-ds.hours[0]),context,0]).sum()
            arrays['kriging_h'][i]=mu[:,None];arrays['kriging_variance'][i]=np.diag(cov)
            pv=np.diag(cov)[a]+np.diag(cov)[b]-2*cov[a,b]
            if pv.min()<=0:raise FloatingPointError('Nonpositive pair variance')
            arrays['kriging_pair_variance'][i]=pv
            if i in sample_indices:
                if np.linalg.eigvalsh(cov).min() < -1e-7:raise FloatingPointError('NonPSD joint covariance')
                np.savez_compressed(folder/f'joint_covariance_{i}.npz',covariance=cov,issue=t)
        for name,arr in arrays.items():
            if not np.isfinite(arr[start:end]).all():raise FloatingPointError('Nonfinite annual output:'+name)
            arr.flush()
        write(progress,{'completed_origins':end,'total_origins':n+6,'identity':token,'seconds_this_session':time.monotonic()-started})
        status('terminal_prediction',layout=key,done=end,total=n+6)
    write(done,{'identity':token,'files':{name+'.npy':sha(folder/(name+'.npy')) for name in arrays},'pair_a':a.tolist(),'pair_b':b.tolist(),'pair_strata':strata.tolist()})


def probability_report(error,variance,pair_variance,pairs):
    a,b,bins=pairs;mask=np.isfinite(error);std=np.sqrt(variance)
    def average(v):
        v=np.asarray(v);valid=np.isfinite(v)
        return float(v[valid].mean()) if valid.any() else None
    row={'scope':'Kriging observed ZWD h0; future means persistence only','marginal_crps_mm':average(gaussian_crps(error,std)),'intervals':{}}
    for level in (.5,.8,.9,.95):
        z=ndtri((1+level)/2);row['intervals'][str(level)]={'coverage':average(abs(error[mask])<=z*std[mask]),'width_mm':average(2*z*std[mask])}
    pe=error[:,a]-error[:,b];scores=gaussian_crps(pe,np.sqrt(pair_variance))
    row['pair_crps_mm']={str(k):average(scores[:,bins==k]) for k in range(4)}
    return row


def report_terminal(ds,frozen,truth):
    n=len(truth);q=len(ds.geo['test']);weights=block_weights(n//24,2000,20261212)
    _,groups=np.unique(np.floor(ds.geo['test'][:,:2]*10).astype(int),axis=0,return_inverse=True)
    report={'year':2020,'mode':'post-development supplementary frozen evaluation','registered_stations':q,'valid_stations':int(np.isfinite(truth).any(0).sum()),'target_hours':n,'layouts':{},'primary_composite_mm':{},'freeze_sha256':sha(EVIDENCE/'FREEZE_2020.json')}
    annual_original=ROOT/'artifacts/ground_field_v2/rolling_audit_2020'
    original_summary=json.loads((ROOT/'experiments/us/20261211_ground_field_v2_final_e5_rolling/summary.json').read_text(encoding='utf8'))
    for key in ds.layouts:
        folder=OUT/'evaluation2020'/key;done=json.loads((folder/'complete.json').read_text());rows={};stats={}
        old_receipt=json.loads((annual_original/key/'complete.json').read_text())
        for item in ('pair_a','pair_b','pair_strata'):np.testing.assert_array_equal(done[item],old_receipt[item])
        for name in NAMES+['v24_hybrid_17','v24_hybrid_42','v25_tp_17','v25_tp_42','idw_height3000','climatology']:
            file=folder/(name+'.npy') if name in NAMES else annual_original/key/(name+'.npy')
            expected=done['files'][name+'.npy'] if name in NAMES else old_receipt['files'][name+'.npy']
            if sha(file)!=expected:raise ValueError('Matched prediction hash mismatch:'+name)
            raw=np.load(file,mmap_mode='r');error=target_aligned(raw,n)-truth[:,:,None]
            rows[name]={str(h):point_metrics(error[:,:,h]) for h in range(7)};stats[name]=daily_statistics(error,truth)
            if name=='kriging_h':
                variance=np.load(folder/'kriging_variance.npy',mmap_mode='r')[6:];pairv=np.load(folder/'kriging_pair_variance.npy',mmap_mode='r')[6:]
                rows[name]['probability_h0']=probability_report(error[:,:,0],variance,pairv,(np.asarray(done['pair_a']),np.asarray(done['pair_b']),np.asarray(done['pair_strata'])))
                counts=np.load(folder/'kriging_condition_count.npy',mmap_mode='r')[6:]
                rows[name]['no_current_condition_fallback_origins']=int((counts==0).sum())
        contrasts={}
        for seed in (17,42):
            for name,reference in [(f'xgb_zwd_{seed}',f'v24_hybrid_{seed}'),(f'xgb_tp_{seed}',f'v25_tp_{seed}'),('kriging_h',f'v24_hybrid_{seed}')]:
                contrasts[name+'_minus_'+reference]=paired_intervals(stats[name],stats[reference],weights,groups)
        probability_reference={name:entry['by_lead']['0'] for name,entry in original_summary['layouts'][key]['probability'].items()}
        report['layouts'][key]={'means':rows,'paired':contrasts,'frozen_neural_h0_probability_reference':probability_reference};write(EVIDENCE/'summary_partial.json',clean(report));status('terminal_report',layout=key)
    for name in NAMES+['v24_hybrid_17','v24_hybrid_42','v25_tp_17','v25_tp_42','idw_height3000','climatology']:
        report['primary_composite_mm'][name]=float(np.mean([r['means'][name][str(h)]['rmse_macro_mm'] for k,r in report['layouts'].items() if k.endswith('_0.2') for h in range(7)]))
    write(EVIDENCE/'summary.json',clean(report))
    lines=['# 包1：同输入强基线补充评价','',f'2020全年 {n} 小时、{report["valid_stations"]} 个有效站、9套固定布局。全部参数先在2019及以前冻结，再计算新增基线2020结果。',
           '', '下表为20%主密度三布局的站宏RMSE；树模型按双种子平均，Kriging/GPT3为单个确定性模型。',
           '', '| 模型 | 输入组 | h0 (mm) | F6 (mm) | h0–F6平均 (mm) |','|---|---|---:|---:|---:|']
    for title,names,group in [('Hybrid',['v24_hybrid_17','v24_hybrid_42'],'ZWD历史'),('XGBoost-ZWD',['xgb_zwd_17','xgb_zwd_42'],'ZWD历史'),('Kriging-H',['kriging_h'],'当前ZWD，预报持久性'),('TP',['v25_tp_17','v25_tp_42'],'ZWD+ERA5辅助T/P'),('XGBoost-TP',['xgb_tp_17','xgb_tp_42'],'ZWD+ERA5辅助T/P'),('GPT3',['gpt3'],'无实时观测经验参考')]:
        values=np.array([[r['means'][name][str(h)]['rmse_macro_mm'] for h in range(7)] for key,r in report['layouts'].items() if key.endswith('_0.2') for name in names]);m=values.mean(0)
        lines.append(f'| {title} | {group} | {m[0]:.4f} | {m[6]:.4f} | {m.mean():.4f} |')
    lines+=['','Kriging联合概率结果限h0；各布局站对CRPS、区间覆盖率及配对时间/空间敏感性区间见summary.json。GPT3仅依赖坐标和有效时间，不与观测驱动模型解释为相同信息预算。',
            '', '树模型使用固定4096微批训练面板，不能等同于神经模型的完整训练访问次数。2020已有历史暴露，所有结论限定为开发后补充评价。包2和包3未在本轮启动。']
    (EVIDENCE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(EVIDENCE/'completion.json',{'status':'COMPLETE','scope':'package1','year':2020,'freeze_sha256':sha(EVIDENCE/'FREEZE_2020.json'),'finished_unix':time.time(),'package3_started':False})


def evaluate_terminal(ds,frozen):
    truth=terminal_data(ds,frozen);trees=load_trees(frozen['selected_depth']);gpt=grid_model()
    for key in ds.layouts:forecast_layout(ds,frozen,trees,gpt,key)
    report_terminal(ds,frozen,truth)


def preflight(ds,manifest):
    started=time.monotonic();qgeo=ds.geo['dev'];shapes=[]
    for key in ds.primary:
        issue=int(ds.origins[0]);pos=int(issue-ds.hours[0]);context=ds.layouts[key]
        x=make_features(ds.train,pos,context,ds.geo['train'],qgeo,issue);assert x.shape==(len(qgeo),len(feature_names()));shapes.append(x.shape)
    # Synthetic CUDA smoke, not a scientific candidate or selection result.
    rng=np.random.default_rng(17);sx=rng.normal(size=(256,len(feature_names()))).astype('f4');sy=sx[:,0]+sx[:,1]
    model=xgb.XGBRegressor(n_estimators=2,max_depth=4,device='cuda',tree_method='hist',n_jobs=4).fit(sx,sy)
    model.get_booster().set_param({'device':'cpu','nthread':4})
    assert np.isfinite(model.predict(sx)).all()
    gpt=grid_model();frame=station_frame('dev');mu=gpt_predictions(gpt,ds.origins[:2],frame)
    assert mu.shape==(2,len(frame),7) and np.isfinite(mu).all()
    kmu,kcov=kriging_prediction(ds,int(ds.origins[0]),ds.layouts[ds.primary[0]],qgeo,{'family':'exponential','sill':1000.,'range_km':200.,'nugget':1.},np.zeros(6))
    minimum=float(np.linalg.eigvalsh(kcov).min());assert minimum>0 and np.isfinite(kmu).all()
    write(EVIDENCE/'preflight.json',{'passed':True,'identity':identity(manifest),'seconds':time.monotonic()-started,'feature_shapes':shapes,'gpt3_shape':mu.shape,'real_geometry_covariance_min_eigenvalue':minimum,'scope':'2019 inputs and synthetic CUDA only; no package1 2020 reads'})
