"""Frozen hourly evaluation primitives; input and target readers are separate."""
import math
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from gnss_field.ground_field.data import tokenize
from gnss_field.ground_field.model import ForecastRequest
from gnss_field.ground_field.v25 import MeteoObservation,meteo_tokens


def year_hours(year):
    return np.arange(np.datetime64(f'{year}-01-01','h').astype('i8'),np.datetime64(f'{year+1}-01-01','h').astype('i8'))


class RollingDataset:
    def __init__(self,path,cfg,year,device='cuda',terminal=None):
        self.path=Path(path);self.cfg=cfg;self.year=year;self.device=device
        self.year_hours=year_hours(year);self.mean=np.asarray(cfg['normalization']['mean'],dtype='f4');self.std=np.asarray(cfg['normalization']['std'],dtype='f4')
        with np.load(self.path/'geometry.npz') as z:self.geometry=dict(z)
        if year==2019:
            self.hours=np.load(self.path/'hours.npy');self.train=np.load(self.path/'train.npy',mmap_mode='r')
            self.targets=np.load(self.path/'dev.npy',mmap_mode='r');self.target_hours=self.hours;self.role='dev'
        elif year==2020 and terminal is not None:
            terminal=Path(terminal)
            if not (terminal/'ready.json').exists():raise PermissionError('Terminal data require authorized ready manifest')
            self.hours=np.load(terminal/'hours.npy');self.train=np.load(terminal/'train.npy',mmap_mode='r')
            self.targets=np.load(terminal/'test_2020_targets.npy',mmap_mode='r');self.target_hours=self.year_hours;self.role='test'
        else:raise PermissionError('Only explicit 2019 or prepared 2020 reader')
        if not np.all(np.diff(self.hours)==1):raise ValueError('Input time axis discontinuous')

    def observations(self,issue,context,leads=tuple(range(7)),geometry=None,keys=None):
        if not self.year_hours[0]-6<=issue<=self.year_hours[-1]:raise ValueError('Issue outside frozen replay')
        context=np.asarray(context,dtype=int)
        if 'split' in self.cfg and not set(context)<=set(self.cfg['split']['fit']):raise PermissionError('Conditions outside908 fit')
        pos=int(np.searchsorted(self.hours,issue));lo=pos-167
        if lo<0 or pos>=len(self.hours) or self.hours[pos]!=issue:raise ValueError('History unavailable')
        raw=np.array(self.train[lo:pos+1][:,context,:3])
        tok=tokenize(raw[:,:,:1],self.hours[lo:pos+1],issue,168,self.mean,self.std)
        stats=self.cfg['meteo_normalization'];tp=meteo_tokens(raw[:,:,1:],self.hours[lo:pos+1],issue,168,stats['mean'],stats['std'])
        active=np.isfinite(raw[:,:,:1]).any((0,2));tensor=lambda x:torch.as_tensor(x,device=self.device)
        obs=MeteoObservation(tensor(tok[None]),tensor(self.geometry['train'][context][None]),tensor(active[None]),tensor(tp[None]))
        geo=self.geometry[self.role] if geometry is None else geometry
        keys=tuple(self.geometry[self.role+'_ids'].tolist()) if keys is None else tuple(keys)
        lead=tensor(np.asarray(leads,dtype='f4'))
        return obs,ForecastRequest(tensor(np.asarray(geo,dtype='f4')[None]),lead,keys,issue+lead.long()[None])

    def labels(self,issue,leads):
        times=issue+np.asarray(leads,dtype=int);q=len(self.geometry[self.role]);y=np.full((q,len(times)),np.nan,dtype='f4')
        valid=(times>=self.year_hours[0])&(times<=self.year_hours[-1])
        # Never index a target outside the authorized scoring year, even temporarily.
        indices=np.searchsorted(self.target_hours,times[valid])
        y[:,valid]=np.asarray(self.targets[indices,:,0]).T
        return y,np.isfinite(y)

    def truth(self):
        ix=np.searchsorted(self.target_hours,self.year_hours)
        return np.asarray(self.targets[ix,:,0],dtype='f4')


def gaussian_crps(error,std):
    std=np.asarray(std);z=np.asarray(error)/std
    return std*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))


def target_aligned(prediction,n):
    if len(prediction)!=n+6:raise ValueError('Exactly six warmup origins required')
    return np.stack([prediction[np.arange(n)+6-h,:,h] for h in range(7)],-1)


def point_metrics(error,mask=None):
    e=np.asarray(error,dtype='f8');mask=np.isfinite(e) if mask is None else mask&np.isfinite(e)
    count=mask.sum(0);sse=np.where(mask,e*e,0).sum(0);active=count>0;v=e[mask]
    if not len(v):return {'count':0}
    return {'count':len(v),'stations':int(active.sum()),'rmse_macro_mm':float(np.sqrt(sse[active]/count[active]).mean()),
        'rmse_micro_mm':float(np.sqrt(np.mean(v*v))),'mae_mm':float(np.mean(abs(v))),'bias_mm':float(v.mean()),
        'p95_mm':float(np.quantile(abs(v),.95))}


def rolling_metrics(aligned,truth,raw=None):
    n=len(truth);valid=np.isfinite(truth);out={'leads':{},'revisions':{},'regimes':{}}
    change=np.full_like(truth,np.nan);change[6:]=abs(truth[6:]-truth[:-6])
    regimes={'stable_le5':change<=5,'moderate_5_15':(change>5)&(change<=15),'rapid_gt15':change>15}
    for h in range(7):
        error=aligned[:,:,h]-truth;row=point_metrics(error,valid)
        if raw is not None:
            persistence=raw[np.arange(n)+6-h,:,0]-truth;p=point_metrics(persistence,valid)
            row['model_h0_persistence']=p
            row['skill_vs_model_h0_persistence']=1-row['rmse_macro_mm']/p['rmse_macro_mm'] if p.get('rmse_macro_mm',0)>0 else None
        out['leads'][str(h)]=row
        if h==0:continue
        old=aligned[:,:,h];now=aligned[:,:,0];revision=now-old;jump=aligned[:,:,h-1]-old
        def stats(v):
            v=v&valid&np.isfinite(old)&np.isfinite(now);r=revision[v];j=jump[v];old_error=(truth-old)[v]
            if not len(r):return {'count':0}
            strong=abs(old_error)>5
            correlation=float(np.corrcoef(now[v],old[v])[0,1]) if np.std(now[v])>0 and np.std(old[v])>0 else None
            return {'count':len(r),'rms_mm':float(np.sqrt(np.mean(r.astype('f8')**2))),
                'mae_mm':float(np.mean(abs(r))),'p95_mm':float(np.quantile(abs(r),.95)),
                'jump_rms_mm':float(np.sqrt(np.mean(j.astype('f8')**2))),'correlation':correlation,
                'self_correction_rate':float(np.mean(abs((now-truth)[v])<abs(old_error))),
                'tie_rate':float(np.mean(abs((now-truth)[v])==abs(old_error))),
                'direction_count':int(strong.sum()),'direction_accuracy':float(np.mean(np.sign(r[strong])==np.sign(old_error[strong]))) if strong.any() else None}
        out['revisions'][str(h)]=stats(valid)
        for name,mask in regimes.items():out['regimes'].setdefault(name,{})[str(h)]=stats(mask)
    return out


def daily_statistics(error,truth):
    n,q,h=error.shape;days=n//24;e=error.reshape(days,24,q,h).astype('f8');valid=np.isfinite(e)
    return {'sse':np.where(valid,e*e,0).sum(1),'count':valid.sum(1)}
