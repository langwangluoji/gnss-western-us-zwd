"""Explicit physical control and probability heads with frozen mean/marginals."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import FieldPrediction


def transport(obs,request,mean,std,height_m=None):
    """Current-hour IDW in physical mm; no hidden-query observations or stale fill."""
    values=obs.tokens[:,:,-1,0]*std+mean
    valid=(obs.tokens[:,:,-1,1]>0)&obs.station_mask&torch.isfinite(values)
    values=torch.where(valid,values,0)
    distance=((request.geometry[:,:,None,:2]-obs.geometry[:,None,:,:2]).square().sum(-1)*1e6).clamp_min(1.)
    weights=valid[:,None,:]/distance
    moved=values[:,None,:].expand(-1,request.geometry.shape[1],-1)
    if height_m is not None:
        dz=(obs.geometry[:,None,:,2]-request.geometry[:,:,None,2])*3000
        moved=moved*torch.exp(dz/height_m)
    total=weights.sum(-1);base=(weights*moved).sum(-1)/total.clamp_min(1e-12)
    base=torch.where(total>0,base,torch.as_tensor(mean,device=base.device))
    return ((base-mean)/std)[:,:,None].expand(-1,-1,len(request.leads))


def internal_split(frame,seed=20261209,fraction=.1):
    frame=frame[frame.role=='train'].reset_index(drop=True)
    units=np.random.default_rng(seed).permutation(np.sort(frame.unit.unique()));chosen=[];count=0
    for unit in units:
        chosen.append(unit);count+=int((frame.unit==unit).sum())
        if count>=round(len(frame)*fraction):break
    cal=np.flatnonzero(frame.unit.isin(chosen));fit=np.flatnonzero(~frame.unit.isin(chosen));layouts={}
    groups=frame.physical_group.to_numpy();units=np.unique(groups[fit])
    for seed in (20261210,20261211,20261212):
        order=np.random.default_rng(seed).permutation(units)
        for fraction in (.1,.2,.4):
            kept=[];n=0
            for g in order:
                kept.append(g);n+=int((groups[fit]==g).sum())
                if n>=round(len(fit)*fraction):break
            layouts[f'{seed}_{fraction}']=fit[np.isin(groups[fit],kept)].tolist()
    return {'fit':fit.tolist(),'calibration':cal.tolist(),'layouts':layouts}


class CalibratedField(nn.Module):
    def __init__(self,mean_model,feature_dim=256,rank=32):
        super().__init__();self.mean_model=mean_model
        for p in mean_model.parameters():p.requires_grad_(False)
        self.scale=nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,64),nn.SiLU(),nn.Linear(64,1))
        self.correlation=nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,64),nn.SiLU(),nn.Linear(64,rank))
        nn.init.zeros_(self.scale[-1].weight);nn.init.constant_(self.scale[-1].bias,float(np.log(np.expm1(.4))))
        nn.init.normal_(self.correlation[-1].weight,std=.01);nn.init.zeros_(self.correlation[-1].bias)
        self.use_correlation=False

    def get_extra_state(self):
        return {'use_correlation':self.use_correlation}

    def set_extra_state(self,state):
        self.use_correlation=bool(state['use_correlation'])

    def freeze_scale(self):
        for p in self.scale.parameters():p.requires_grad_(False)

    def distribution(self,features):
        sigma=F.softplus(self.scale(features).squeeze(-1))+.02
        b=self.correlation(features) if self.use_correlation else torch.zeros(*features.shape[:-1],self.correlation[-1].out_features,device=features.device,dtype=features.dtype)
        norm=torch.sqrt(1+b.square().sum(-1))
        return sigma[:,:,None]*b/norm[:,:,None],sigma/norm

    def forward(self,obs,req):
        self.mean_model.eval()
        with torch.no_grad():p=self.mean_model(obs,req)
        f,d=self.distribution(p.features.detach())
        return FieldPrediction(p.mean,f,d,p.inverse,p.support,model_version='ground-field-v2.1-calibrated',features=p.features)


def draw_indices(split,rng,groups,role='mean',queries=64):
    if role not in ('mean','calibration'):raise ValueError('Unknown training stage')
    fit=np.asarray(split['fit']);fraction=float(rng.choice([.1,.2,.4]));chosen=[];n=0
    for g in rng.permutation(np.unique(groups[fit])):
        chosen.append(g);n+=int((groups[fit]==g).sum())
        if n>=round(len(fit)*fraction):break
    context=fit[np.isin(groups[fit],chosen)]
    pool=fit[~np.isin(groups[fit],chosen)] if role=='mean' else np.asarray(split['calibration'])
    query=rng.choice(pool,min(queries,len(pool)),replace=False)
    return context,query


def climatology_features(geometry,hours):
    g=np.asarray(geometry);h=np.asarray(hours);season=h*2*np.pi/(365.25*24);day=h*2*np.pi/24
    clock=np.stack([np.sin(season),np.cos(season),np.sin(2*season),np.cos(2*season),np.sin(day),np.cos(day)],-1)
    return np.concatenate([np.ones((*g.shape[:-1],1)),g,clock,g[...,:3]**2,g[...,:3]*clock[...,:1],g[...,:3]*clock[...,1:2]],-1)
