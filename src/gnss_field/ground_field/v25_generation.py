"""Context-only latent generator and unbiased ensemble scores (no clipping)."""
import hashlib
import json
import math
import numpy as np
import torch
from torch import nn


class LatentGenerator(nn.Module):
    def __init__(self,context_dim=128,rank=64):
        super().__init__();self.rank=rank
        self.velocity=nn.Sequential(nn.Linear(rank+context_dim+1,128),nn.SiLU(),nn.Linear(128,rank))
        nn.init.zeros_(self.velocity[-1].weight);nn.init.zeros_(self.velocity[-1].bias)

    def forward(self,z,context,steps=4):
        if z.ndim!=2 or context.shape[0]!=1 or steps<1:raise ValueError('Single fixed context and positive ODE steps required')
        c=context.expand(len(z),-1);dt=1/steps
        def velocity(state,t):
            return self.velocity(torch.cat([state,c,torch.full_like(state[:,:1],t)],-1))
        for i in range(steps):
            first=velocity(z,i*dt);second=velocity(z+dt*first,(i+1)*dt)
            z=z+dt*(first+second)/2
        return z


def keyed_draws(count,rank,keys,leads,seed,condition,device='cpu',stream='score'):
    def draw(identity,size):
        payload=json.dumps([seed,condition,stream,identity],ensure_ascii=False,separators=(',',':')).encode()
        number=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')
        return np.random.default_rng(number).standard_normal(size).astype('f4')
    z=np.stack([draw(['latent',m],rank) for m in range(count)])
    columns=[draw(['nugget',str(key),int(lead)],count) for key in keys for lead in leads]
    e=np.stack(columns,axis=1) if columns else np.empty((count,0),dtype='f4')
    return torch.as_tensor(z,device=device),torch.as_tensor(e,device=device)


def energy_score(samples,target,mask):
    mask=mask&torch.isfinite(target)
    if not mask.any():raise ValueError('No valid score coordinates')
    x=samples[:,mask];y=target[mask];k=len(x)
    if k<2:raise ValueError('Unbiased Energy Score needs >=2 independent members')
    first=torch.linalg.vector_norm(x-y,dim=-1).mean()
    pair=torch.pdist(x).sum()/(k*(k-1))
    return (first-pair)/math.sqrt(int(mask.sum()))


def ensemble_crps(samples,target):
    k=len(samples)
    if k<2:raise ValueError('CRPS needs >=2 members')
    # Sum of unordered absolute differences, computed with order statistics.
    ordered=samples.sort(dim=0).values
    coeff=(2*torch.arange(k,device=samples.device)-k+1).reshape(k,*([1]*(samples.ndim-1)))
    pair=(ordered*coeff).sum(0)/(k*(k-1))
    return (samples-target).abs().mean(0)-pair
