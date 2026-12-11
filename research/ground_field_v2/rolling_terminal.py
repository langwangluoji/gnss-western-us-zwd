"""Explicitly authorized terminal-year reader. Never used by Stage A."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gnss_field.ground_field.data import sha
from research.ground_field_v2.v22_run import write
from research.ground_field_v2.rolling import year_hours


def parse_terminal(lines,station):
    selected=[]
    for line in lines:
        if not line.strip() or line.lstrip().startswith('*'):continue
        fields=line.split(maxsplit=2)
        if len(fields)>1 and fields[1].split(':')[0] in ('20','2020'):selected.append(line)
    if not selected:return np.empty(0,dtype='i8'),np.empty((0,3),dtype='f4')
    f=pd.read_csv(io.StringIO('\n'.join(selected)),sep=r'\s+',header=None,usecols=[0,1,5,9,10],names=['station','epoch','zwd','temperature','pressure'])
    if not f.station.str.upper().eq(station.upper()).all():raise ValueError('Station mismatch')
    ep=f.epoch.str.split(':',expand=True).astype(int);day=ep[1].to_numpy();sec=ep[2].to_numpy()
    valid=(day>=1)&(day<=366)&(sec>=0)&(sec<86400)&(sec%3600==0)
    hours=year_hours(2020)[0]+(day-1)*24+sec//3600
    values=f[['zwd','temperature','pressure']].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f4')
    for j,(lo,hi) in enumerate([(0,700),(180,340),(400,1100)]):
        values[~(valid&np.isfinite(values[:,j])&(values[:,j]>=lo)&(values[:,j]<=hi)),j]=np.nan
    result=pd.DataFrame(values[valid],index=hours[valid]);dup=result.index.duplicated(keep=False)
    for h,g in result[dup].groupby(level=0):
        bad=g.nunique(dropna=False).to_numpy()>1;result.loc[h,np.flatnonzero(bad)]=np.nan
    result=result[~result.index.duplicated()].sort_index()
    return result.index.to_numpy(),result.to_numpy(dtype='f4')


def prepare_terminal(root,data,out,manifest,stage_a_complete):
    if not manifest.get('user_authorized_2020') or not stage_a_complete.exists():raise PermissionError('Stage A completion and explicit2020 authorization required')
    stage=json.loads(stage_a_complete.read_text(encoding='utf8'))
    if stage.get('status')!='COMPLETE' or stage.get('year')!=2019 or stage.get('terminal_2020_read') is not False or stage.get('test_sources_opened')!=0:raise PermissionError('Invalid Stage A completion')
    sealed=root/'experiments/us/20261211_ground_field_v2_final_e5_rolling/E5_FREEZE_MANIFEST.json'
    if stage.get('freeze_sha256')!=sha(sealed) or json.loads(sealed.read_text(encoding='utf8'))!=manifest:raise PermissionError('Stage A freeze mismatch')
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'ready.json').exists():
        ready=json.loads((out/'ready.json').read_text(encoding='utf8'))
        if ready.get('manifest_identity')!=identity:raise ValueError('Terminal cache identity mismatch')
        for name,digest in ready['files'].items():
            if sha(out/name)!=digest:raise ValueError('Terminal cache hash mismatch')
        return ready
    with np.load(data/'geometry.npz') as z:geometry=dict(z)
    cache=out/'station_cache';cache.mkdir(exist_ok=True)
    jobs=[('train',i,str(geometry['train_ids'][i])) for i in manifest['fit']]
    jobs += [('test',i,str(s)) for i,s in enumerate(geometry['test_ids'])]
    def one(job):
        role,i,station=job;dest=cache/(role+'_'+station+'.npz');source=root/'research_pipeline/data/pwv_data'/(station.lower()+'.pwv.gz')
        receipt=cache/(role+'_'+station+'.json')
        if dest.exists() and receipt.exists():
            meta=json.loads(receipt.read_text())
            if sha(dest)!=meta['cache_sha256'] or sha(source)!=meta['source_sha256']:raise ValueError('Station cache hash mismatch')
            return job,meta
        lines=[];inside=False
        with gzip.open(source,'rt',encoding='utf8') as stream:
            for line in stream:
                if line.startswith('+TROP/SOLUTION'):inside=True;continue
                if line.startswith('-TROP/SOLUTION'):inside=False;continue
                if inside:
                    if line.lstrip().startswith('*'):
                        expected=['SITE','EPOCH','TROTOT','STDDEV','PWV','TROWET','TRODRY','ERAZTD','ERAPWV','TEMP','PRESS','TM']
                        if [x.strip('_') for x in line.lstrip('*').split()]!=expected:raise ValueError('Unknown source columns')
                    else:
                        parts=line.split(maxsplit=2)
                        if len(parts)>1 and parts[1].split(':')[0] in ('20','2020'):lines.append(line)
        h,v=parse_terminal(lines,station)
        if role=='test':v=v[:,:1] # target meteorology never enters the terminal dataset
        tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,hours=h,values=v);tmp.replace(dest)
        meta={'station':station,'role':role,'source_sha256':sha(source),'retained_year':2020,'records':len(h),'cache_sha256':sha(dest)}
        write(receipt,meta);return job,meta
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,future in enumerate(as_completed([pool.submit(one,j) for j in jobs]),1):
            job,meta=future.result();receipts.append(meta)
            if i%50==0:print(json.dumps({'stage':'terminal_prepare','done':i,'total':len(jobs)}),flush=True)
    hours=np.arange(np.datetime64('2016-01-01','h').astype('i8'),np.datetime64('2021-01-01','h').astype('i8'))
    old=np.load(data/'train.npy',mmap_mode='r');cut=len(old)
    expected=np.arange(hours[0],year_hours(2020)[0])
    if cut!=35064 or not np.array_equal(np.load(data/'hours.npy'),expected):raise ValueError('Unexpected pre2020 input timeline')
    train=np.lib.format.open_memmap(out/'train.npy',mode='w+',dtype='f4',shape=(len(hours),len(geometry['train_ids']),3));train[:]=np.nan
    for start in range(0,cut,512):
        end=min(start+512,cut);train[start:end]=old[start:end]
    target=np.lib.format.open_memmap(out/'test_2020_targets.npy',mode='w+',dtype='f4',shape=(8784,len(geometry['test_ids']),1));target[:]=np.nan
    for role,i,station in jobs:
        with np.load(cache/(role+'_'+station+'.npz')) as z:
            hh=z['hours'];v=z['values'];indices=hh-year_hours(2020)[0]
            if role=='train':train[cut+indices,i,:]=v
            else:target[indices,i,:]=v
    train.flush();target.flush();np.save(out/'hours.npy',hours)
    result={'status':'READY','manifest_identity':identity,'user_authorized_2020':True,'condition_sources_opened':len(manifest['fit']),
        'test_sources_opened':len(geometry['test_ids']),'retained_target_year':2020,'train_hours':len(hours),'target_hours':8784,
        'sources':sorted(receipts,key=lambda r:(r['role'],r['station'])),
        'files':{name:sha(out/name) for name in ('train.npy','test_2020_targets.npy','hours.npy')}}
    write(out/'ready.json',result);return result
