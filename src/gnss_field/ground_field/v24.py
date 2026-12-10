"""Shared-encoder hybrid and explicit late-start patience; opt-in only."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from .v22 import EvolvingField, Selection
from .model import GeoAttention


def gate_context(qgeo,station_geo,valid,lead):
    # Geometry: xy in Mm, elevation in units of 3000 m. Null is never passed.
    distance=torch.linalg.vector_norm(qgeo[:,:,None,:2]-station_geo[:,None,:,:2],dim=-1)*1000
    distance=distance.masked_fill(~valid[:,None,:],float('inf'))
    nearest=distance.min(-1).values
    has=valid.any(-1)[:,None].expand_as(nearest)
    ties=(distance==nearest[...,None]) & valid[:,None,:]
    dz=(qgeo[:,:,None,2]-station_geo[:,None,:,2]).abs()*3
    height=dz.masked_fill(~ties,float('inf')).min(-1).values
    nearest=torch.where(has,nearest,torch.full_like(nearest,1000.))
    height=torch.where(has,height,torch.zeros_like(height))
    density=(valid.sum(-1)/908.)[:,None].expand_as(nearest)
    return torch.stack([has.to(qgeo.dtype),torch.log1p(nearest/50),height,density,lead/48],-1)


class HybridField(EvolvingField):
    def __init__(self,operator='hybrid',**kwargs):
        if operator!='hybrid':raise ValueError('HybridField requires hybrid operator')
        super().__init__(operator='latent',**kwargs)
        self.operator='hybrid'
        width=self.input.out_features
        self.decode_point=GeoAttention(width,radii_km=(50,100,200,400))
        self.gate=nn.Sequential(nn.Linear(2*width+5,64),nn.SiLU(),nn.Linear(64,width))
        nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,-.85)
        self.intervention=None
        self.last_gate=None

    def forward(self,obs,req):
        result=super().forward(obs,req)
        result.model_version='ground-field-v2.4-hybrid'
        return result

    def decode_queries(self,hidden,memory,qg,mg,mv,obs,encoded,lead):
        b=hidden.shape[0]
        stations=torch.cat([encoded[:,:,-1],self.null.expand(b,-1,-1)],1)
        geo=torch.cat([obs.geometry,torch.zeros_like(obs.geometry[:,:1])],1)
        valid=torch.cat([obs.station_mask,~obs.station_mask.any(-1,keepdim=True)],1)
        pt=self.decode_point(hidden,stations,qg,geo,valid)
        lat=self.decode(hidden,memory,qg,mg,mv)
        context=gate_context(qg,obs.geometry,obs.station_mask,lead)
        g=self.gate(torch.cat([pt,lat,context],-1)).sigmoid()
        self.last_gate=g.detach()
        if self.intervention=='fixed':g=torch.full_like(g,.3)
        if self.intervention=='zero_point':pt=torch.zeros_like(pt)
        if self.intervention=='zero_latent':lat=torch.zeros_like(lat)
        return g*pt+(1-g)*lat


@dataclass
class LateSelection(Selection):
    patience_started: bool=False

    def observe(self,score,step,start=20000,min_delta=.03):
        if not math.isfinite(score):raise ValueError('Nonfinite monitoring score')
        improved=score<self.best_saved
        if improved:self.best_saved=score
        if step>=start:
            if not self.patience_started:
                self.best_patience=score;self.stale=0;self.patience_started=True
            elif score<self.best_patience-min_delta:self.best_patience=score;self.stale=0
            else:self.stale+=1
        return improved
