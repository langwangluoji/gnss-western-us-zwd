"""Opt-in v2.2 mechanisms; historical GroundField checkpoints stay unchanged."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from .model import GroundField, GeoAttention, FieldPrediction


@dataclass
class Selection:
    best_saved: float = float('inf')
    best_patience: float = float('inf')
    stale: int = 0

    def update(self,score,min_delta=.05):
        improved=score<self.best_saved
        if improved:self.best_saved=score
        if score<self.best_patience-min_delta:self.best_patience=score;self.stale=0
        else:self.stale+=1
        return improved


def clock(hours):
    hours=hours.double()
    day=torch.remainder(hours,24)*(2*math.pi/24)
    year=torch.remainder(hours,365.25*24)*(2*math.pi/(365.25*24))
    return torch.stack([day.sin(),day.cos(),year.sin(),year.cos()],-1).float()


class DirectionalAttention(GeoAttention):
    def __init__(self,width,heads=4,radii_km=None):
        super().__init__(width,heads,radii_km)
        self.edge=nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,heads))
        nn.init.zeros_(self.edge[-1].weight);nn.init.zeros_(self.edge[-1].bias)

    def geometric_bias(self,qgeo,kgeo):
        delta=kgeo[:,None,:,:3]-qgeo[:,:,None,:3]
        xy=delta[...,:2]*10;dz=delta[...,2]*3
        distance=torch.linalg.vector_norm(xy,dim=-1)
        edge=torch.cat([xy,torch.log1p(distance)[...,None],dz[...,None],dz.abs()[...,None]],-1)
        return super().geometric_bias(qgeo,kgeo)+self.edge(edge).permute(0,3,1,2)


def hole_trigger(train_quantiles,dev_quantiles):
    return bool(np.any(np.asarray(train_quantiles)<.8*np.asarray(dev_quantiles)))


def hole_context(context,geometry,centres,radius_km=100.):
    distance=np.linalg.norm(geometry[context,None,:2]-centres[None,:,:2],axis=-1).min(1)*1000
    keep=distance>=radius_km
    fallback=not keep.any()
    if fallback:keep[np.argmax(distance)]=True
    return np.asarray(context)[keep],fallback


def difference_loss(prediction,target,mask):
    valid=mask[...,1:]&mask[...,:-1]&torch.isfinite(target[...,1:])&torch.isfinite(target[...,:-1])
    safe=torch.nan_to_num(target)
    delta=(prediction[...,1:]-prediction[...,:-1])-(safe[...,1:]-safe[...,:-1])
    return delta[valid].square().mean() if valid.any() else prediction.sum()*0


class EvolvingField(GroundField):
    def __init__(self,query_clock=False,directional=False,history_frames=False,rollout=False,
                 incremental=False,fine_count=64,**kwargs):
        kwargs.setdefault('null_fallback_only',True)
        kwargs.setdefault('radii_km',(50,100,200,400))
        super().__init__(**kwargs)
        self.query_clock=query_clock;self.history_frames=history_frames;self.rollout=rollout
        self.incremental=incremental;self.fine_count=fine_count
        if not 0<fine_count<len(self.anchors):raise ValueError('Invalid fine/coarse split')
        if rollout and not history_frames:raise ValueError('Rollout requires historical latent frames')
        if history_frames and self.operator!='latent':raise ValueError('History frames require latent operator')
        width=self.input.out_features
        # Common modules initialize identically across arms; new modules follow them.
        if query_clock:
            self.clock_projection=nn.Linear(4,width,bias=False)
        if directional:
            for name in ('aggregate','up','down','decode'):
                old=getattr(self,name);new=DirectionalAttention(width,radii_km=kwargs['radii_km'])
                new.load_state_dict(old.state_dict(),strict=False);setattr(self,name,new)
        if history_frames:
            layer=nn.TransformerEncoderLayer(width,4,2*width,dropout=0,batch_first=True)
            self.frame_temporal=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        if rollout:self.stepper=nn.GRUCell(width+4,width)

    def station_history(self,obs):
        b,s,t,_=obs.tokens.shape
        tokens=torch.nan_to_num(torch.where(obs.station_mask[:,:,None,None],obs.tokens,0))
        x=self.input(tokens)+self.geo(obs.geometry)[:,:,None]
        causal=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        return self.temporal(x.reshape(b*s,t,-1),mask=causal).reshape(b,s,t,-1)

    def spatial(self,a,ag):
        n=self.fine_count;fine,coarse=a[:,:n],a[:,n:]
        coarse=self.up(coarse,fine,ag[:,n:],ag[:,:n]);fine=self.down(fine,coarse,ag[:,:n],ag[:,n:])
        return torch.cat([fine,coarse],1)

    def memory(self,x,valid,geo):
        b=x.shape[0]
        x=torch.cat([x,self.null.expand(b,-1,-1)],1)
        geo=torch.cat([geo,torch.zeros(b,1,8,device=x.device)],1)
        valid=torch.cat([valid,~valid.any(-1,keepdim=True)],1)
        if self.operator=='point':return x,geo,valid
        ag=self.anchors[None].expand(b,-1,-1)
        a=self.aggregate(self.geo(ag),x,ag,geo,valid)
        return self.spatial(a,ag),ag,None

    def encode_frames(self,obs,encoded=None):
        encoded=self.station_history(obs) if encoded is None else encoded
        t=encoded.shape[2];frames=[]
        for offset in (12,9,6,3,1,0):
            idx=t-1-offset
            # Frame activity is derived from its causal prefix, not final-window activity.
            valid=(obs.tokens[:,:,:idx+1,1]>0).any(-1)&obs.station_mask
            frames.append(self.memory(encoded[:,:,idx],valid,obs.geometry)[0])
        return torch.stack(frames,1)

    def forward(self,obs,req):
        b,s,t,_=obs.tokens.shape;q=req.geometry.shape[1];requested=req.leads
        if len(req.keys)!=q or not torch.isfinite(requested).all() or (requested<0).any() or (requested!=requested.floor()).any():raise ValueError('Invalid query/leads')
        mapping={}
        for i,key in enumerate(req.keys):
            if key in mapping and not torch.equal(req.geometry[:,i],req.geometry[:,mapping[key]]):raise ValueError('Duplicate geometry mismatch')
            mapping[key]=i
        issue=None
        if req.target_hours is not None:
            if req.target_hours.shape!=(b,len(requested)):raise ValueError('target_hours must be B,H')
            issues=req.target_hours.double()-requested.double()[None]
            if not torch.isfinite(issues).all() or not torch.equal(issues,issues[:,:1].expand_as(issues)):raise ValueError('Inconsistent issue time')
            issue=issues[:,0]
        if (self.query_clock or self.rollout) and issue is None:raise ValueError('Absolute target hours required')
        leads=torch.arange(int(requested.max())+1,device=requested.device,dtype=requested.dtype) if self.incremental else requested
        h=len(leads);encoded=self.station_history(obs)
        if self.history_frames:
            frames=self.encode_frames(obs,encoded);_,k,n,d=frames.shape
            seq=frames.permute(0,2,1,3).reshape(b*n,k,d)
            mask=torch.triu(torch.ones(k,k,device=seq.device,dtype=torch.bool),diagonal=1)
            memory=self.frame_temporal(seq,mask=mask)[:,-1].reshape(b,n,d)
            mg=self.anchors[None].expand(b,-1,-1);mv=None
        else:memory,mg,mv=self.memory(encoded[:,:,-1],obs.station_mask,obs.geometry)
        states=None
        if self.rollout:
            states=[memory]
            for step in range(1,int(leads.max())+1):
                c=clock(issue+step)[:,None].expand(-1,memory.shape[1],-1)
                update=self.stepper(torch.cat([memory,c],-1).flatten(0,1),memory.flatten(0,1)).reshape_as(memory)
                memory=self.spatial(memory+.1*update,mg);states.append(memory)
        qg=req.geometry[:,:,None,:].expand(-1,-1,h,-1).reshape(b,q*h,8)
        lead=leads[None,None,:].expand(b,q,-1).reshape(b,q*h)
        timing=torch.stack([lead/48,torch.sin(lead*2*math.pi/24),torch.cos(lead*2*math.pi/24)],-1)
        hidden=self.query(torch.cat([qg,timing],-1))
        if self.query_clock:
            hours=(issue[:,None]+leads[None])[:,None].expand(-1,q,-1).reshape(b,q*h)
            hidden=hidden+self.clock_projection(clock(hours))
        if states is None:hidden=self.decode_queries(hidden,memory,qg,mg,mv,obs,encoded,lead)
        else:
            split=hidden.reshape(b,q,h,-1);decoded=[]
            for j,l in enumerate(leads.tolist()):decoded.append(self.decode(split[:,:,j],states[int(l)],req.geometry,mg,None))
            hidden=torch.stack(decoded,2).reshape(b,q*h,-1)
        features=self.head(hidden);mu=self.mean_head(features).reshape(b,q,h)
        if self.incremental:mu=mu.cumsum(-1)
        take=requested.long() if self.incremental else torch.arange(h,device=leads.device)
        mu=mu[:,:,take];features=features.reshape(b,q,h,-1)[:,:,take].reshape(b,q*len(take),-1)
        factor=self.factor_head(features);diag=torch.nn.functional.softplus(self.scale_head(features).squeeze(-1))+.02
        pairs={};inverse=[]
        for key in req.keys:
            for l in requested.tolist():
                pair=(key,l)
                if pair not in pairs:pairs[pair]=len(pairs)
                inverse.append(pairs[pair])
        return FieldPrediction(mu,factor,diag,torch.tensor(inverse,device=mu.device),obs.station_mask.sum(-1),'ground-field-v2.2',features)

    def decode_queries(self,hidden,memory,qg,mg,mv,obs,encoded,lead):
        return self.decode(hidden,memory,qg,mg,mv)
