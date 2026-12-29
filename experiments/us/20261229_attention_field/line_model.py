"""One-dimensional random field. Only explicit signal inputs reach the network."""
from pathlib import Path
import json
import numpy as np
import torch as t
from torch import nn

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "artifacts/ground_field_v2/attention_field/line"
CFG = json.loads((HERE/"line_design.json").read_text(encoding="utf8"))
VAR = 1.0 + CFG["measurement_sd"]**2
SCENES = ("east", "hidden", "cue_off", "block", "scattered", "empty")


def simulate(rng, n, scene, noise=CFG["measurement_sd"]):
    """x=0,5 at ages 0..5 sample independent translated coefficients U[-5:11].
    'east' = one x=0 receiver with known propagation direction.
    Missing cue corresponds to withholding both endpoint ages at both receivers.
    All groups are defined before drawing the random field.
    """
    multi = rng.random(n) < 0.5 if scene == "train" else np.full(n, scene != "east")
    sign = np.where(multi & (rng.random(n)<0.5), -1, 1)
    if scene != "train" and scene != "east":
        sign = np.where(np.arange(n)%2 == 0, 1, -1)
    cue = multi & ((rng.random(n)<0.8) if scene == "train" else (scene not in ("cue_off", "empty")))
    u = rng.normal(size=(n,16))
    j = 5+np.array([0,5])[None,:,None]+sign[:,None,None]*np.arange(6)[None,None,:]
    obs = u[np.arange(n)[:,None,None],j]+noise*rng.normal(size=(n,2,6))
    val = obs[:,:,1:5].copy()
    mask = np.ones_like(val,dtype=bool)
    mask[:,1] = multi[:,None]
    if scene == "train":
        drop = rng.random(n)<.25
        mask &= (~drop[:,None,None]) | (rng.random(mask.shape)>.38)
    if scene in ("block","scattered"):
        # identical deletion count and marginal inclusion over the four ages.
        a = (np.arange(n)//2)%2
        code = np.array([[1,1,0,0],[0,0,1,1]] if scene=="block"
                        else [[1,0,1,0],[0,1,0,1]],bool)
        mask[:] = code[a,None,:]
    if scene == "empty":
        mask[:] = False
    val *= mask
    # Evidence for the matching boundary knots in each direction.
    pairs = np.stack([obs[:,:,5],obs[:,::-1,0]],-1)
    features = np.stack([(pairs[:,:,0]-pairs[:,:,1])**2,
                         (pairs[:,:,0]+pairs[:,:,1])**2],-1)
    features *= cue[:,None,None]
    x = np.concatenate([val,mask.astype(float),features,
                        np.broadcast_to(multi[:,None,None],(n,2,1))],-1)
    return x.astype("float32"),u[:,6:10].astype("float32"),sign


def oracle(x, sign=None, var=VAR):
    """p(d | observed), interior conditional means and marginal variances."""
    z = x.astype(np.float64)
    diff,sm = z[:,:,8],z[:,:,9]
    # log L(correlated pair) - log L(independent pair), omit common constant
    s = (sm/(var+1) - diff/(var-1))/(4*var)
    p = np.exp(s-s.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    if sign is not None:
        p = np.stack([sign==1,sign==-1],1).astype(float)
    p[z[:,0,10]==0] = (1,0)
    val,mask = z[:,:,:4].copy(),z[:,:,4:8].copy()
    val[:,1] = val[:,1,::-1].copy()
    mask[:,1] = mask[:,1,::-1].copy()
    mu = val/var
    m = np.einsum("bs,bsq->bq",p,mu)
    v = np.einsum("bs,bsq->bq",p,1-mask/var+mu**2)-m**2
    return m,v,p


def normalize(scores, valid):
    # Zero, finite output even when a complete bank is missing.
    return scores.masked_fill(~valid,-1.e6).softmax(-1)*valid


class LagBank(nn.Module):
    """Single temporal attention read with K scalar channels + spatial read.
    A/B are strictly linear conditional on the visible support in east mode.
    A/C share temporal weights before decoding at any requested offset.
    """
    def __init__(self, arm, k):
        super().__init__()
        self.arm, self.k = arm,k
        self.head = nn.Parameter(.15*t.randn(k,4))
        self.offset = nn.Parameter(.05*t.randn(4,k,4),requires_grad=arm in "BD")
        self.content = nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,k*4))
        self.content.requires_grad_(arm in "CD")
        self.decode = nn.Parameter(t.ones(4,k)/k+.04*t.randn(4,k))
        self.gate = nn.Parameter(t.tensor([-0.1,0.]))
        self.register_buffer("flip",t.arange(3,-1,-1))

    def forward(self,x, intervention=None, return_gate=False):
        y,mask = x[:,:,:4],x[:,:,4:8].bool()
        b = len(y)
        logits = self.head[None,None,None,:,:]
        if self.arm in "BD":
            logits = logits + self.offset[None,None,:,:,:]
        if self.arm in "CD":
            logits = logits+self.content(y).view(b,2,1,self.k,4)
        w = normalize(logits,mask[:,:,None,None,:])
        summary = (w*y[:,:,None,None,:]).sum(-1)
        # x=0 and x=5 have opposite ordering of the same four distances.
        pred = (summary*self.decode).sum(-1)
        values = t.stack([pred[:,0],pred[:,1].index_select(1,self.flip)],1)
        score = (x[:,:,8:10]*self.gate).sum(-1)
        score = t.stack([score[:,0],score[:,1].masked_fill(x[:,0,10]==0,-1.e6)],1)
        if intervention == "copy4":
            score = score + score.new_tensor([np.log(4.),0.])
        if intervention == "split4":
            score = t.cat([score[:,:1].expand(-1,4)-np.log(4.),score[:,1:]],1)
            values = t.cat([values[:,:1].expand(-1,4,-1),values[:,1:]],1)
        p = score.softmax(1)
        if intervention in ("same","opposite"):
            # Evaluation rows alternate true sign. The model never sees sign.
            p = p.roll(2 if intervention=="same" else 1,0)
        out = (values*p[:,:,None]).sum(1)
        return (out,p) if return_gate else out
