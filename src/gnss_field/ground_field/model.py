"""Query-independent latent field and projectively consistent Gaussian outputs."""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as functional


@dataclass
class ObservationBatch:
    tokens: torch.Tensor  # B, S, T, 3V+7
    geometry: torch.Tensor  # B, S, 8; x/y Mm, height/3km, terrain, coast
    station_mask: torch.Tensor  # B, S


@dataclass
class ForecastRequest:
    geometry: torch.Tensor  # B, Q, 8
    leads: torch.Tensor  # H
    keys: tuple[str,...]
    target_hours: torch.Tensor | None = None  # B,H absolute UTC hours; optional for v2.0


@dataclass
class FieldPrediction:
    mean: torch.Tensor  # B,Q,H, normalized target units
    factor: torch.Tensor  # B,QH,R
    diagonal_std: torch.Tensor  # B,QH
    inverse: torch.Tensor  # QH maps repeated random variables to unique indices
    support: torch.Tensor
    model_version: str='ground-field-v2.0'
    features: torch.Tensor | None = None

    def covariance(self):
        same=self.inverse[:,None]==self.inverse[None,:]
        return self.factor@self.factor.transpose(-1,-2)+self.diagonal_std[:,:,None]*self.diagonal_std[:,None,:]*same

    def sample(self,count):
        b,n,r=self.factor.shape
        z=torch.randn(count,b,r,device=self.factor.device,dtype=self.factor.dtype)
        e=torch.randn(count,b,int(self.inverse.max())+1,device=z.device,dtype=z.dtype)
        draws=torch.einsum('bnr,kbr->kbn',self.factor,z)+self.diagonal_std*e[:,:,self.inverse]
        return (draws+self.mean.flatten(1)).reshape(count,*self.mean.shape)

    def to_mm(self,mean,std):
        return FieldPrediction(self.mean*std+mean,self.factor*std,self.diagonal_std*std,self.inverse,self.support,self.model_version)


def unique_supervision(y,mask,inverse):
    identity=torch.arange(len(inverse),device=inverse.device)
    if torch.equal(inverse,identity):return identity,y,mask&torch.isfinite(y)
    first=[];ys=[];ms=[]
    for key in torch.unique(inverse,sorted=True):
        ix=torch.where(inverse==key)[0];first.append(ix[0]);values=y[:,ix];valid=mask[:,ix]&torch.isfinite(values)
        selected=values.gather(1,valid.long().argmax(1)[:,None]).squeeze(1)
        if ((values-selected[:,None]).abs()[valid]>1e-6).any():raise ValueError('Conflicting labels for one query key and lead')
        ys.append(torch.where(valid.any(1),selected,0));ms.append(valid.any(1))
    return torch.stack(first),torch.stack(ys,1),torch.stack(ms,1)


def gaussian_nll(mu,f,d,y,mask,inverse=None):
    """Mean per-observed-coordinate NLL; missing labels use principal submatrices."""
    if inverse is not None:
        ix,y,mask=unique_supervision(y,mask,inverse);mu=mu[:,ix];f=f[:,ix];d=d[:,ix]
    values=[]
    for i in range(len(mu)):
        k=mask[i]&torch.isfinite(y[i])
        if not k.any():continue
        residual=y[i,k]-mu[i,k];factor=f[i,k];diag=d[i,k]
        u=factor/diag[:,None];v=residual/diag
        chol=torch.linalg.cholesky(torch.eye(f.shape[-1],device=f.device,dtype=f.dtype)+u.T@u)
        rhs=u.T@v
        quad=v@v-rhs@torch.cholesky_solve(rhs[:,None],chol).squeeze(-1)
        logdet=2*torch.log(diag).sum()+2*torch.log(torch.diagonal(chol)).sum()
        values.append((quad+logdet+k.sum()*math.log(2*math.pi))/(2*k.sum()))
    if not values:raise ValueError('No valid supervised labels')
    return torch.stack(values).mean()


class GeoAttention(nn.Module):
    def __init__(self,width,heads=4,radii_km=None):
        super().__init__();self.heads=heads;self.attention=nn.MultiheadAttention(width,heads,dropout=0,batch_first=True)
        self.norm=nn.LayerNorm(width);self.ffn=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,width))
        self.height_scale=nn.Parameter(torch.tensor(.1))
        if radii_km is None:self.distance_scale=nn.Parameter(torch.tensor(1.))
        else:
            if len(radii_km)!=heads or min(radii_km)<=0:raise ValueError('One positive radius per head required')
            self.log_radius_km=nn.Parameter(torch.tensor(radii_km,dtype=torch.float32).log())

    def geometric_bias(self,qgeo,kgeo):
        distance=(qgeo[:,:,:2,None]-kgeo[:,:,:2].transpose(1,2)[:,None]).square().sum(2)
        height=(qgeo[:,:,2,None]-kgeo[:,None,:,2]).abs()
        if hasattr(self,'log_radius_km'):
            radius=self.log_radius_km.exp()/1000
            return -.5*distance[:,None]/radius[None,:,None,None].square()-functional.softplus(self.height_scale)*height[:,None]
        bias=-functional.softplus(self.distance_scale)*distance-functional.softplus(self.height_scale)*height
        return bias[:,None].expand(-1,self.heads,-1,-1)

    def forward(self,q,k,qgeo,kgeo,valid=None):
        bias=self.geometric_bias(qgeo,kgeo)
        if valid is not None:bias=bias.masked_fill(~valid[:,None,None,:],float('-inf') if hasattr(self,'log_radius_km') else -1e4)
        bias=bias.reshape(-1,q.shape[1],k.shape[1])
        x=q+self.attention(q,k,k,attn_mask=bias,need_weights=False)[0]
        return x+self.ffn(self.norm(x))


class GroundField(nn.Module):
    def __init__(self,width=128,rank=32,input_dim=10,operator='latent',anchor_geometry=None,
                 null_fallback_only=False,radii_km=None,physical_height_m=None,normalization=None):
        super().__init__();self.operator=operator
        self.null_fallback_only=null_fallback_only;self.physical_height_m=physical_height_m
        if physical_height_m is not None:
            if normalization is None or physical_height_m<=0:raise ValueError('Physical branch requires normalization and positive height')
            self.register_buffer('normalization',torch.tensor(normalization,dtype=torch.float32))
        self.input=nn.Linear(input_dim,width);self.geo=nn.Linear(8,width)
        layer=nn.TransformerEncoderLayer(width,4,width*2,dropout=0,activation='gelu',batch_first=True,norm_first=False)
        self.temporal=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.null=nn.Parameter(torch.zeros(1,1,width))
        if anchor_geometry is None:
            nodes=[]
            for size in (8,4):
                yy,xx=torch.meshgrid(torch.linspace(-1.4,1.4,size),torch.linspace(-.8,.8,size),indexing='ij')
                a=torch.zeros(size*size,8);a[:,:2]=torch.stack([xx.flatten(),yy.flatten()],-1);nodes.append(a)
            anchor_geometry=torch.cat(nodes)
        self.register_buffer('anchors',torch.as_tensor(anchor_geometry,dtype=torch.float32))
        self.aggregate=GeoAttention(width,radii_km=radii_km);self.up=GeoAttention(width,radii_km=radii_km);self.down=GeoAttention(width,radii_km=radii_km)
        self.query=nn.Linear(11,width);self.decode=GeoAttention(width,radii_km=radii_km)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU())
        self.mean_head=nn.Linear(2*width,1);self.factor_head=nn.Linear(2*width,rank);self.scale_head=nn.Linear(2*width,1)
        nn.init.normal_(self.factor_head.weight,std=.005)
        if physical_height_m is not None:
            nn.init.zeros_(self.mean_head.weight);nn.init.zeros_(self.mean_head.bias)

    def forward(self,observations,request):
        b,s,t,_=observations.tokens.shape;q=request.geometry.shape[1];h=len(request.leads)
        if len(request.keys)!=q:raise ValueError('Query keys mismatch')
        mapping={};inv=[]
        for j,key in enumerate(request.keys):
            if key in mapping and not torch.equal(request.geometry[:,j],request.geometry[:,mapping[key]]):raise ValueError('Duplicate key has different geometry')
            if key not in mapping:mapping[key]=j
            inv.append(list(mapping).index(key))
        if not torch.isfinite(request.leads).all() or (request.leads<0).any():raise ValueError('Invalid lead')
        pairs={};indices=[]
        for key in request.keys:
            for lead in request.leads.tolist():
                pair=(key,lead)
                if pair not in pairs:pairs[pair]=len(pairs)
                indices.append(pairs[pair])
        inverse=torch.tensor(indices,device=request.geometry.device)
        valid=observations.station_mask
        tokens=torch.where(valid[:,:,None,None],observations.tokens,0)
        tokens=torch.nan_to_num(tokens)
        x=self.input(tokens)+self.geo(observations.geometry)[:,:,None]
        causal=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        x=self.temporal(x.reshape(b*s,t,-1),mask=causal)[:,-1].reshape(b,s,-1)
        # A null station makes zero-observation inference defined without NaN softmax.
        x=torch.cat([x,self.null.expand(b,-1,-1)],1)
        geo=torch.cat([observations.geometry,torch.zeros(b,1,8,device=x.device)],1)
        null_valid=~valid.any(-1,keepdim=True) if self.null_fallback_only else torch.ones(b,1,device=x.device,dtype=torch.bool)
        valid=torch.cat([valid,null_valid],1)
        if self.operator=='latent':
            ag=self.anchors[None].expand(b,-1,-1);a=self.aggregate(self.geo(ag),x,ag,geo,valid)
            fine,coarse=a[:,:64],a[:,64:]
            coarse=self.up(coarse,fine,ag[:,64:],ag[:,:64]);fine=self.down(fine,coarse,ag[:,:64],ag[:,64:])
            memory=torch.cat([fine,coarse],1);mg=ag;mv=None
        elif self.operator=='point':memory=x;mg=geo;mv=valid
        else:raise ValueError('Unknown operator')
        qg=request.geometry[:,:,None,:].expand(-1,-1,h,-1).reshape(b,q*h,8)
        lead=request.leads[None,None,:].expand(b,q,-1).reshape(b,q*h)
        timing=torch.stack([lead/48,torch.sin(lead*2*math.pi/24),torch.cos(lead*2*math.pi/24)],-1)
        hidden=self.query(torch.cat([qg,timing],-1));hidden=self.decode(hidden,memory,qg,mg,mv);hidden=self.head(hidden)
        mu=self.mean_head(hidden).reshape(b,q,h);factor=self.factor_head(hidden);d=functional.softplus(self.scale_head(hidden).squeeze(-1))+.02
        if self.physical_height_m is not None:
            from .refinement import transport
            mu=mu+transport(observations,request,self.normalization[0],self.normalization[1],self.physical_height_m)
        support=observations.station_mask.sum(-1)
        return FieldPrediction(mu,factor,d,inverse,support,features=hidden)
