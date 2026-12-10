"""Opt-in meteorological bypass; the ten-dimensional ZWD contract is unchanged."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .data import FieldDataset, tokenize
from .model import ObservationBatch, GeoAttention
from .v24 import HybridField


@dataclass
class MeteoObservation(ObservationBatch):
    meteo: torch.Tensor | None = None


def meteo_tokens(values,hours,issue,length,mean,std):
    return tokenize(values,hours,issue,length,np.asarray(mean),np.asarray(std))[...,:6]


class MeteoDataset(FieldDataset):
    def __init__(self,path,device='cpu',meteo_mean=None,meteo_std=None):
        super().__init__(path,device)
        self.meteo_mean=np.asarray(meteo_mean,dtype='f8')
        self.meteo_std=np.asarray(meteo_std,dtype='f8')
        if self.meteo_mean.shape!=(2,) or self.meteo_std.shape!=(2,) or not np.isfinite(self.meteo_mean).all() or not (self.meteo_std>0).all():
            raise ValueError('Two finite fit-only meteorological statistics required')

    def batch(self,issue,context,query,role='train',history=168,leads=tuple(range(7))):
        obs,req,y,mask=super().batch(issue,context,query,role,history,leads)
        pos=int(np.searchsorted(self.hours,issue));lo=max(0,pos-history+1)
        raw=np.array(self.arrays['train'][lo:pos+1][:,np.asarray(context,dtype=int),1:3])
        tp=meteo_tokens(raw,self.hours[lo:pos+1],issue,history,self.meteo_mean,self.meteo_std)
        obs=MeteoObservation(obs.tokens,obs.geometry,obs.station_mask,torch.as_tensor(tp[None],device=self.device))
        req.target_hours=issue+req.leads.long()[None]
        return obs,req,y,mask


class MeteoHybrid(HybridField):
    def __init__(self,meteo=True,st4=False,**kwargs):
        super().__init__(**kwargs)
        self.meteo_enabled=meteo;self.st4_enabled=st4
        width=self.input.out_features
        if meteo:
            self.meteo_projection=nn.Sequential(nn.Linear(6,width),nn.SiLU(),nn.Linear(width,width))
            nn.init.zeros_(self.meteo_projection[-1].weight);nn.init.zeros_(self.meteo_projection[-1].bias)
        if st4:
            layer=nn.TransformerEncoderLayer(width,4,2*width,dropout=0,batch_first=True)
            self.st4_temporal=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
            self.st4_space=GeoAttention(width,radii_km=(50,100,200,400))
            self.st4_projection=nn.Linear(width,width)
            nn.init.zeros_(self.st4_projection.weight);nn.init.zeros_(self.st4_projection.bias)

    def station_history(self,obs):
        if not self.meteo_enabled:return super().station_history(obs)
        if obs.meteo is None or obs.meteo.shape!=(*obs.tokens.shape[:-1],6):raise ValueError('Meteorological token shape')
        b,s,t,_=obs.tokens.shape
        valid=obs.station_mask[:,:,None,None]
        tokens=torch.nan_to_num(torch.where(valid,obs.tokens,0))
        tp=torch.nan_to_num(torch.where(valid,obs.meteo,0))
        x=self.input(tokens)+self.geo(obs.geometry)[:,:,None]+self.meteo_projection(tp)
        causal=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        return self.temporal(x.reshape(b*s,t,-1),mask=causal).reshape(b,s,t,-1)

    def st4_memory(self,obs,encoded):
        b,s,t,d=encoded.shape
        if t<13:raise ValueError('ST4 needs hourly tokens covering the last 13 hours')
        ag=self.anchors[None].expand(b,-1,-1);frames=[]
        # Last 24 tokens are hourly, so these indices have exact cutoff times.
        for offset in (12,6,3,0):
            ix=t-1-offset
            active=(obs.tokens[:,:,:ix+1,1]>0).any(-1)&obs.station_mask
            states=torch.cat([encoded[:,:,ix],self.null.expand(b,-1,-1)],1)
            geo=torch.cat([obs.geometry,torch.zeros_like(obs.geometry[:,:1])],1)
            active=torch.cat([active,~active.any(-1,keepdim=True)],1)
            frames.append(self.aggregate(self.geo(ag),states,ag,geo,active))
        seq=torch.stack(frames,2).reshape(-1,4,d)
        mask=torch.triu(torch.ones(4,4,device=seq.device,dtype=torch.bool),diagonal=1)
        mixed=self.st4_temporal(seq,mask=mask)[:,-1].reshape(b,len(self.anchors),d)
        return self.st4_projection(self.st4_space(mixed,mixed,ag,ag))

    def decode_queries(self,hidden,memory,qg,mg,mv,obs,encoded,lead):
        if self.st4_enabled:memory=memory+self.st4_memory(obs,encoded)
        return super().decode_queries(hidden,memory,qg,mg,mv,obs,encoded,lead)

    def forward(self,obs,req):
        result=super().forward(obs,req);result.model_version='ground-field-v2.5-meteo'
        return result
