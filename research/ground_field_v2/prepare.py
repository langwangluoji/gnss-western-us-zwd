"""Rebuild candidates and pre-2020 observations; never open test station labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from gnss_field.ground_field.data import assign_roles,read_station,sha
from tools.terrain_diffusion.data import static_geometry
from tools.terrain_diffusion.coast_features import CRS,load_coast,distance_to_coast

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'artifacts/legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1'


def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def prepare(out,workers=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'contract.json').exists():raise FileExistsError('Immutable prepared dataset')
    headers=STUDY/'01_inventory/pwv_local/global_station_headers.csv';f=pd.read_csv(headers)
    f=f[f.lat.between(25,50)&f.lon.between(-125,-110)].copy()
    raw=ROOT/'research_pipeline/data/pwv_data';f['raw_exists']=[(raw/(s.lower()+'.pwv.gz')).exists() for s in f.station]
    f['eligible']=f.raw_exists&(f.header_start<'2019-01-01')&(f.header_end>='2016-01-01')
    f[['station','header_start','header_end','raw_exists','eligible']].to_csv(out/'candidate_audit.csv',index=False)
    region_count=len(f);f=f[f.eligible].sort_values('station').reset_index(drop=True)
    transform=Transformer.from_crs(4326,CRS,always_xy=True);f['x'],f['y']=transform.transform(f.lon.to_numpy(),f.lat.to_numpy());f['height']=f.ellipsoidal_height_m
    # Deduplicate physical sites by geometry, with transitive closure.
    parent=list(range(len(f)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in sorted(cKDTree(f[['x','y']]).query_pairs(100)):
        if abs(f.height[a]-f.height[b])<=50:parent[root(b)]=root(a)
    f['physical_group']=[root(i) for i in range(len(f))]
    lines,coast=load_coast(ROOT/'research/engine/results/20261125_temporal_continuous_data/coast_source')
    f['coast_km']=distance_to_coast(f[['x','y']].to_numpy()/1000,lines)
    split=assign_roles(f);columns=['station','lat','lon','x','y','height','physical_group','unit','coast_km','role']
    split[columns].to_csv(out/'split.csv',index=False)
    old=pd.read_csv(ROOT/'docs/superpowers/specs/assets/20261123_diffusion_v2/station_assignment_proposal.csv')
    audit={'region_headers':region_count,'eligible':len(split),'recovered_outside_old905':int((~split.station.isin(old.station)).sum()),'role_counts':split.role.value_counts().to_dict(),'physical_site_tolerance_m':100,'height_tolerance_m':50,'split_seed':20261209,'header_inventory_sha256':sha(headers),'coast':coast,'test_sources_opened':0,'source_type':'CAS_AIR retrospective GNSS ZTD + ERA5-assisted wet/dry separation; TEMP/PRESS not certified in-situ','primary_model_inputs':['TROWET_mm'],'time_basis':'nominal source product hour; publication delay unknown; replay only'}
    write(out/'source_audit.json',audit)
    hours=np.arange(np.datetime64('2016-01-01','h').astype('i8'),np.datetime64('2020-01-01','h').astype('i8'));np.save(out/'hours.npy',hours)
    arrays={};frames={};geometries={};layouts={}
    for role in ('train','dev','test'):
        frame=split[split.role==role].reset_index(drop=True);frames[role]=frame
        static,_=static_geometry(frame);geometries[role]=np.c_[static,frame.coast_km.to_numpy()/500].astype('f4')
        if role!='test':
            arrays[role]=np.lib.format.open_memmap(out/(role+'.npy'),mode='w+',dtype='f4',shape=(len(hours),len(frame),3));arrays[role][:]=np.nan
        if role=='train':
            groups=frame.physical_group.to_numpy();units=np.unique(groups)
            for seed in (20261210,20261211,20261212):
                order=np.random.default_rng(seed).permutation(units)
                for fraction in (.1,.2,.4):
                    # Fixed prefixes of physical groups, nested across densities.
                    total=0;chosen=[]
                    for unit in order:
                        chosen.append(unit);total+=int((groups==unit).sum())
                        if total>=round(len(frame)*fraction):break
                    layouts[f'{seed}_{fraction}']=np.flatnonzero(np.isin(groups,chosen)).tolist()
    np.savez(out/'geometry.npz',**geometries,**{role+'_ids':f.station.to_numpy(dtype='U') for role,f in frames.items()},train_groups=frames['train'].physical_group.to_numpy())
    write(out/'layouts.json',layouts)
    jobs=[(role,i,s) for role in arrays for i,s in enumerate(frames[role].station)];sources=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(read_station,raw/(s.lower()+'.pwv.gz'),s,role):(role,i) for role,i,s in jobs}
        for count,future in enumerate(as_completed(futures),1):
            role,i=futures[future];h,v,meta=future.result();ix=np.searchsorted(hours,h);inside=(ix<len(hours))&(h>=hours[0]);arrays[role][ix[inside],i]=v[inside];sources.append(meta)
            if count%25==0:print(json.dumps({'stage':'prepare','done':count,'total':len(jobs)}),flush=True)
    for a in arrays.values():a.flush()
    cutoff=int(np.searchsorted(hours,np.datetime64('2019-01-01','h').astype('i8')))
    v=arrays['train'][:cutoff,:,0];mean=float(np.nanmean(v));std=max(float(np.nanstd(v)),1.)
    write(out/'normalization.json',{'mean':[mean],'std':[std],'scope':'train stations 2016-2018; ZWD only'})
    write(out/'sources.json',sorted(sources,key=lambda x:x['station']))
    write(out/'contract.json',{'status':'PRE2020_DEVELOPMENT_READY','test_sources_opened':0,'terminal_2020_read':False,'audit':audit,'files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'normalization':{'mean':mean,'std':std}})
    print(json.dumps({'stage':'ready','counts':audit['role_counts'],'mean':mean,'std':std}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();prepare(a.out,a.workers)
