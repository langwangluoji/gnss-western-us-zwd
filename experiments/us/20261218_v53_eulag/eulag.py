"""Two-way Eulerian/Lagrangian state exchange inside the v4.8 frame encoder."""
from pathlib import Path
import sys,hashlib,time,math,json
import pandas as pd
here=Path(__file__).resolve().parent
prev=here.parent/'20261217_v48_joint'
sys.path.insert(0,str(prev))
import joint
from joint import nn,t,np,tr,obs,root,sp,extra,gpu,mlp,normalize
from run import hours,orig,groups
out=root/'v53_eulag'/'matched'
out.mkdir(exist_ok=True)
arms=('continue','graph','static','mobile')
steps=3000
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Exchange(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.sign=1.
        self.register_buffer('times',t.tensor([0.,0.,0.,1.,0.,0.,1.]),persistent=False)
        self.start=mlp(18,32,24)
        self.pull=nn.Linear(24,24)
        self.push=nn.Linear(24,24)
        self.proposal=mlp(48,48,26)
        self.fuse=mlp(50,48,24)
        self.project=nn.Linear(24,96)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def attend(self,query,src,qpos,spos,valid,proj):
        off=qpos[:,:,None]-spos[:,None]
        cost=off[...,:2].square().sum(-1)/(.075**2)+off[...,2].abs()*3
        logits=(proj(query)@src.transpose(-1,-2))/math.sqrt(24)
        return normalize(logits-cost,valid[:,None])@src

    def forward(self,raw,g,mask):
        # raw includes ZWD, differences, availability, geography and clocks
        b,n,nt,_=raw.shape
        frames=self.start(t.cat([raw[:,:,::3],g[:,:,None].expand(-1,-1,3,-1)],-1))
        state=frames[:,:,0]
        known=mask & raw[:,:,0,2].bool()
        anchor=g[...,:3]
        pos=anchor
        writes=[state*0]
        for k in (1,2):
            old=frames[:,:,k-1]+writes[-1]
            if self.arm=='graph':state=old
            valid=mask & raw[:,:,3*(k-1),2].bool()
            state=t.where(known[...,None],state,old)
            pos=t.where(known[...,None],pos,anchor)
            known=known|valid
            msg=self.attend(state,old,pos,anchor,valid,self.pull)
            a=self.proposal(t.cat([state,msg],-1))
            state=(state+a[...,:24]).tanh()
            v=a[...,24:]
            v=v/(1+v.square().sum(-1,keepdim=True)).sqrt()
            sign=self.sign if self.arm=='mobile' else 0.
            pos=pos+t.nn.functional.pad(v*(sign*.18),(0,1))
            e=frames[:,:,k]
            # Transported state returns to a stationary node. Two velocity channels
            # stay in every matched arm, only the displacement differs.
            back=self.attend(e,state,anchor,pos,known,self.push)
            writes.append(self.fuse(t.cat([e,back,v],-1))*mask[...,None])
        self.displacement=(pos-anchor).detach()[...,:2].norm(dim=-1)*1000
        z=writes[0]
        return self.project(t.stack([z,z,z,writes[1],z,z,writes[2]],2))*self.times[None,None,:,None]

class Model(joint.Model):
    def __init__(self,arm,seed):
        super().__init__('joint')
        path=joint.out/f'joint_{seed}'/'final.pt'
        assert sha(path)==pd.read_csv(prev/'manifest.csv').set_index(['arm','seed']).loc[('joint',seed),'weights']
        self.load_state_dict(t.load(path,map_location='cpu',weights_only=True))
        if arm!='continue':
            self.exchange=Exchange(arm)
            self.frame.register_forward_hook(self.insert)
    def encode(self,x,g,active,*args):
        self.meta=g,active
        return super().encode(x,g,active,*args)
    def insert(self,module,args,y):
        return y+self.exchange(args[0],*self.meta)

def plan(seed):
    seq=tr.schedule(seed,26000+steps)
    return [a[26000:].clone() for a in seq]

def check():
    args,y=obs.batch(*(x[0] for x in tr.schedule(17,8)))
    with t.no_grad():
        base=Model('continue',17).cuda().eval()(*args)[0]
    for arm in arms[1:]:
        t.manual_seed(17)
        net=Model(arm,17).cuda()
        p=net(*args)[0]
        t.testing.assert_close(p,base,atol=.0001,rtol=.0001)
        p.mean().backward()
        assert net.exchange.project.weight.grad.abs().sum()>0
        nn.init.normal_(net.exchange.project.weight,std=.03)
        with t.no_grad():
            p=net(*args)[0]
            t.testing.assert_close(p,net(*args[:-1],t.randn_like(args[-1]))[0])
            earlier=net.prior[0].clone()
            x=args[0].clone();x[...,-1]+=100
            net(x,*args[1:])
            t.testing.assert_close(earlier,net.prior[0])
        print(arm,sum(p.numel() for p in net.exchange.parameters()),flush=True)
if __name__=='__main__':check()

