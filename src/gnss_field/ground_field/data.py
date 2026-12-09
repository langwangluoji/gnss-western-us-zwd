"""Causal inputs and a fresh spatial split for Ground Field v2."""
from pathlib import Path
import calendar
import gzip
import hashlib
import io
import numpy as np
import pandas as pd


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def assign_roles(frame, seed=20261209):
    f=frame.sort_values('station').reset_index(drop=True).copy()
    n=len(f);parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for keys in [f.physical_group, list(zip(np.floor(f.x/1e5),np.floor(f.y/1e5)))]:
        seen={}
        for i,k in enumerate(keys):
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    f['unit']=[root(i) for i in range(n)]
    cuts=np.quantile(f.height,[1/3,2/3]);strata=np.searchsorted(cuts,f.height)*2+(f.coast_km.to_numpy()>=100)
    groups=[];rng=np.random.default_rng(seed)
    for unit,g in f.groupby('unit',sort=True):
        counts=np.r_[len(g),np.bincount(strata[g.index],minlength=6)]
        groups.append((unit,counts,rng.random()))
    groups.sort(key=lambda z:(-z[1][0],z[2]))
    total=sum(g[1] for g in groups);target=np.array([.7,.15,.15])[:,None]*total
    actual=np.zeros_like(target);assigned={}
    for unit,c,_ in groups:
        costs=[]
        for k in range(3):
            trial=actual.copy();trial[k]+=c
            costs.append(np.sum((trial-target)**2/np.maximum(target,1)))
        k=int(np.argmin(costs));actual[k]+=c;assigned[unit]=['train','dev','test'][k]
    f['role']=f.unit.map(assigned)
    return f


def parse_records(lines, station):
    selected=[]
    for line in lines:
        if not line.strip() or line.lstrip().startswith('*'):continue
        fields=line.split(maxsplit=2)
        if len(fields)<3:continue
        ep=fields[1].split(':')
        if len(ep)!=3:raise ValueError('Invalid epoch')
        y=int(ep[0]);y=y+2000 if y<80 else y+1900 if y<100 else y
        if 2016<=y<=2019:selected.append(line)
    if not selected:return np.empty(0,dtype='i8'),np.empty((0,3),dtype='f4')
    f=pd.read_csv(io.StringIO('\n'.join(selected)),sep=r'\s+',header=None,usecols=[0,1,5,9,10],names=['station','epoch','zwd','temperature','pressure'])
    if not f.station.str.upper().eq(station.upper()).all():raise ValueError('Station mismatch')
    ep=f.epoch.str.split(':',expand=True).astype(int);years=ep[0].to_numpy();years=np.where(years<80,years+2000,years)
    day=ep[1].to_numpy();sec=ep[2].to_numpy();on=(day>=1)&(day<=np.array([366 if calendar.isleap(y) else 365 for y in years]))&(sec>=0)&(sec<86400)&(sec%3600==0)
    h=np.array([int(np.datetime64(f'{y}-01-01','h').astype('i8')) for y in years])+(day-1)*24+sec//3600
    v=f[['zwd','temperature','pressure']].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f4')
    for j,(lo,hi) in enumerate([(0,700),(180,340),(400,1100)]):
        v[~(on&np.isfinite(v[:,j])&(v[:,j]>=lo)&(v[:,j]<=hi)),j]=np.nan
    result=pd.DataFrame(v[on],index=h[on])
    duplicated=result.index.duplicated(keep=False)
    for hour,g in result[duplicated].groupby(level=0):
        bad=g.nunique(dropna=False).to_numpy()>1
        result.loc[hour,np.flatnonzero(bad)]=np.nan
    result=result[~result.index.duplicated()].sort_index()
    return result.index.to_numpy(),result.to_numpy(dtype='f4')


def read_station(path,station,role):
    if role not in ('train','dev'):raise PermissionError('Test station source cannot be opened during development')
    lines=[];header=[];inside=False
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('+TROP/SOLUTION'):inside=True;continue
            if line.startswith('-TROP/SOLUTION'):inside=False;continue
            if inside:
                if line.lstrip().startswith('*'):
                    expected=['SITE','EPOCH','TROTOT','STDDEV','PWV','TROWET','TRODRY','ERAZTD','ERAPWV','TEMP','PRESS','TM']
                    if [x.strip('_') for x in line.lstrip('*').split()]!=expected:raise ValueError('Unknown source columns')
                else:
                    # Filter by textual epoch BEFORE converting any observation values.
                    parts=line.split(maxsplit=2)
                    if len(parts)>=2 and parts[1].split(':')[0] in ('16','17','18','19','2016','2017','2018','2019'):lines.append(line)
            elif len(header)<100:header.append(line.strip())
    h,v=parse_records(lines,station)
    return h,v,{'station':station,'role':role,'sha256':sha(path),'records_pre2020':len(h),'finite':np.isfinite(v).sum(0).tolist(),'time_basis':'source nominal hour','availability_mode':'assumed_nominal_replay','publication_delay_known':False,'header':header}


def tokenize(values,hours,issue,length,mean,std,available=None):
    hours=np.asarray(hours);start=issue-length+1
    ix=np.searchsorted(hours,np.arange(start,issue+1));hit=ix<len(hours);hit&=hours[np.minimum(ix,len(hours)-1)]==np.arange(start,issue+1)
    raw=np.full((length,*values.shape[1:]),np.nan,dtype='f4');raw[hit]=values[ix[hit]]
    if available is not None:
        arrival=np.full_like(raw,np.inf);arrival[hit]=available[ix[hit]];raw[~(np.isfinite(arrival)&(arrival<=issue))]=np.nan
    valid=np.isfinite(raw);norm=np.where(valid,(raw-mean)/std,0.)
    age=np.empty_like(raw)
    for i in range(length):age[i]=np.where(valid[i],0,(age[i-1]+1 if i else length))
    bins=[(i,i+3) for i in range(0,length-24,3)]+[(i,i+1) for i in range(length-24,length)]
    tokens=[]
    for lo,hi in bins:
        count=valid[lo:hi].sum(0);avg=norm[lo:hi].sum(0)/np.maximum(count,1)
        coverage=count/(hi-lo);mid=start+(lo+hi-1)/2
        clock=np.array([np.sin(mid*2*np.pi/24),np.cos(mid*2*np.pi/24),np.sin(mid*2*np.pi/(365.25*24)),np.cos(mid*2*np.pi/(365.25*24)),(lo-length+1)/336,(hi-length)/336,(hi-lo)/3],dtype='f4')
        tokens.append(np.concatenate([avg,coverage,np.log1p(age[hi-1])/np.log(337),np.broadcast_to(clock,(len(avg),7))],-1))
    return np.stack(tokens,1).astype('f4')


class FieldDataset:
    """Development-only reader. Test and 2020 access require a separate final runner."""
    def __init__(self,path,device='cpu'):
        import json
        self.path=Path(path);self.device=device
        self.hours=np.load(self.path/'hours.npy');self.arrays={r:np.load(self.path/(r+'.npy'),mmap_mode='r') for r in ('train','dev')}
        with np.load(self.path/'geometry.npz') as g:self.geometry={k:g[k] for k in g.files}
        norm=json.loads((self.path/'normalization.json').read_text(encoding='utf-8'));self.mean=np.array(norm['mean'],dtype='f4');self.std=np.array(norm['std'],dtype='f4')

    def batch(self,issue,context,query,role='train',history=168,leads=tuple(range(7))):
        import torch
        from .model import ObservationBatch,ForecastRequest
        start2019=int(np.datetime64('2019-01-01','h').astype('i8'));start2020=int(np.datetime64('2020-01-01','h').astype('i8'))
        if role not in ('train','dev') or issue>=start2020 or issue+max(leads)>=start2020:raise PermissionError('Development reader refuses test/2020 targets')
        leads=np.asarray(leads)
        if not leads.size or not np.isfinite(leads).all() or (leads<0).any() or (leads!=np.floor(leads)).any():raise ValueError('Leads must be nonnegative integer hours')
        leads=leads.astype(int)
        if history not in (72,168,336):raise ValueError('Unsupported history window')
        if issue not in self.hours or issue+max(leads)>self.hours[-1]:raise ValueError('Issue or target outside data coverage')
        if role=='train' and issue+max(leads)>=start2019:raise PermissionError('Training ends in 2018')
        if role=='dev' and issue<start2019:raise PermissionError('Development labels are 2019 only')
        context=np.asarray(context,dtype=int);query=np.asarray(query,dtype=int)
        if context.size==0 or query.size==0 or (context<0).any() or (context>=len(self.geometry['train'])).any() or (query<0).any() or (query>=len(self.geometry[role])).any():raise ValueError('Invalid station index')
        if role=='train' and np.intersect1d(self.geometry['train_groups'][context],self.geometry['train_groups'][query]).size:raise ValueError('Physical context/query overlap')
        pos=int(np.searchsorted(self.hours,issue));lo=max(0,pos-history+1)
        raw=np.array(self.arrays['train'][lo:pos+1][:,context,:1])
        tok=tokenize(raw,self.hours[lo:pos+1],issue,history,self.mean,self.std)
        active=np.isfinite(raw).any((0,2))
        targets=np.array(self.arrays[role][pos+np.asarray(leads)][:,query,0]).T
        mask=np.isfinite(targets);target=np.where(mask,(targets-self.mean[0])/self.std[0],0).astype('f4')
        def tensor(x):return torch.as_tensor(x,device=self.device)
        obs=ObservationBatch(tensor(tok[None]),tensor(self.geometry['train'][context][None]),tensor(active[None]))
        req=ForecastRequest(tensor(self.geometry[role][query][None]),tensor(np.asarray(leads,dtype='f4')),tuple(self.geometry[role+'_ids'][query].tolist()))
        return obs,req,tensor(target[None]),tensor(mask[None])
