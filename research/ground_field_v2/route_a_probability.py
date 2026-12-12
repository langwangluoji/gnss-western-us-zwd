"""Joint attribution and marginal-preserving distance calibration."""
import numpy as np
import pandas as pd
import torch
from research.ground_field_v2 import v22_run as engine
from research.ground_field_v2.frozen_four import (DATA, TERMINAL, OUT, V5, ROOT, sha, read,
    write, RollingDataset, EVIDENCE, check_assets, load_models, pair_panel)
from research.ground_field_v2.rolling import gaussian_crps
from research.ground_field_v2.frozen_four_scores import metrics

E = ROOT/'experiments/us/20261212_route_a'
BANDS = ['0-50','50-150','150-300','300+']
FREQ = np.random.default_rng(20261212).standard_normal((2,32))


def adjust(f,d,geo,alpha,scale):
    # f: [window,station,endpoint,rank], d: diagonal standard deviation
    if not alpha and not scale:
        return f,d
    norm = np.sum(f**2,-1)
    if alpha:
        assert norm.min()>0
        f = f*np.sqrt(1+alpha*d**2/norm)[...,None]
    if scale:
        angle = (geo[:,:2]*1000@FREQ/scale).astype(f.dtype)[None,:,None,:]
        c,s = np.cos(angle),np.sin(angle)
        x,y = f[...,::2],f[...,1::2]
        f = np.stack([c*x-s*y,s*x+c*y],axis=-1).reshape(f.shape)
    diag = d*np.sqrt(1-alpha)
    np.testing.assert_allclose((f*f).sum(-1)+diag**2,norm+d**2,rtol=3e-6)
    return f,diag


def variances(f,d,a,b):
    sq = lambda x: (x*x).sum(-1)
    noise = d[:,a]**2+d[:,b]**2
    diff = f[:,a]-f[:,b]
    single = sq(diff)+noise
    inc = sq(f[:,:,1]-f[:,:,0])
    total = noise.sum(-1)
    v = sq(f)+d**2
    table = {'h0':single[:,:,0], 'F6':single[:,:,1],
             'independent':(v[:,a]+v[:,b]).sum(-1),
             'space':single.sum(-1), 'time':inc[:,a]+inc[:,b]+total,
             'full':sq(diff[:,:,1]-diff[:,:,0])+total}
    assert all(np.isfinite(x).all() and x.min()>0 for x in table.values())
    return table


def verify():
    rng = np.random.default_rng(17)
    f = rng.normal(size=(1,2,2,64))
    d = rng.random((1,2,2))
    geo = rng.normal(size=(2,2))
    ff,dd = adjust(f,d,geo,.5,250)
    for x,z in [(f,d),(ff,dd)]:
        v = variances(x,z,[0],[1])
        mat = x.reshape(4,-1)
        cov = mat@mat.T+np.diag(z.ravel()**2)
        c = np.array([-1,1,1,-1])
        i = np.arange(4)
        for k,mask in [('independent',np.eye(4)),('space',np.equal.outer(i%2,i%2)),
                       ('time',np.equal.outer(i//2,i//2)),('full',1)]:
            np.testing.assert_allclose(v[k][0,0],c@(cov*mask)@c)


def blocks(geo,err,f,d,configs,meta,cal=False):
    a,b,bins = pair_panel(geo)
    diff = err[:,a]-err[:,b]
    double = diff[:,:,1]-diff[:,:,0]
    rows = []
    for alpha,scale in configs:
        parts = []
        for i in range(0,len(d),64):
            ff,dd = adjust(f[i:i+64],d[i:i+64],geo,alpha,scale)
            parts.append(variances(ff,dd,a,b))
        for k in parts[0]:
            if (cal or alpha or scale) and k not in ('h0','F6','full'):
                continue
            error = diff[:,:,0] if k=='h0' else diff[:,:,1] if k=='F6' else double
            var = np.concatenate([p[k] for p in parts])
            for j,band in enumerate(BANDS):
                scores = metrics(error,var,bins==j)
                rows.append(dict(meta,alpha=alpha,scale=scale,contrast=k,band=band,**scores))
    return rows


def predict(net,obs,req,ds):
    base,prob = net
    pred = base(obs,req)
    f,d = prob.distribution(pred.features)
    mu = pred.mean[0].cpu().numpy().reshape(-1,7)*ds.std[0]+ds.mean[0]
    f = f[0].cpu().numpy().reshape(len(mu),7,64)[:,[0,6]]*ds.std[0]
    d = d[0].cpu().numpy().reshape(len(mu),7)[:,[0,6]]*ds.std[0]
    return mu,f,d


def calibrate(nets,layouts,cfg):
    engine.OUT = DATA.parent/'refinement_v4_backbone'
    ds,_ = engine.load()
    q = np.asarray(cfg['split']['calibration'])
    assert len(q)==120 and len(cfg['split']['fit'])==908
    times = np.linspace(ds.hours[0]+167,int(np.datetime64('2019-01-01','h').astype(int))-7,90,dtype=int)
    configs = [(a,l) for a in [0,.25,.5] for l in [0,1000,500,250]]
    rows = []
    for key,ctx in layouts.items():
        for name,net in nets.items():
            vals = []
            for t in times:
                obs,req,y,mask = ds.batch(int(t),ctx,q)
                mu,f,d = predict(net,obs,req,ds)
                truth = np.where(mask.cpu().numpy(),y.cpu().numpy()*ds.std[0]+ds.mean[0],np.nan).reshape(-1,7)
                vals.append(((mu-truth)[:,[0,6]],f,d))
            rows.extend(blocks(ds.geometry['train'][q],*map(np.stack,zip(*vals)),configs,
                               dict(layout=key,name=name),True))
            print('calibration',key,name,flush=True)
    df = pd.DataFrame(rows)
    assert len(df)==6*12*12
    df.to_csv(E/'calibration.csv',index=False)
    scores = df.groupby(['alpha','scale'],sort=False).crps.mean()
    alpha,scale = scores.idxmin()
    lock = dict(alpha=float(alpha),scale=int(scale),score=float(scores.min()),
                original=float(scores.loc[(0,0)]),sha256=sha(E/'calibration.csv'))
    write(E/'calibration_lock.json',lock)
    print(lock,flush=True)
    return alpha,scale


@torch.inference_mode()
def main():
    verify()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    mf = read(EVIDENCE[2020]/'E5_FREEZE_MANIFEST.json')
    check_assets(mf)
    cfg = read(V5/'protocol.json')
    layouts = {k:v for k,v in mf['layouts'].items() if k.endswith('_0.2')}
    nets = load_models({'models':{k:v for k,v in mf['models'].items() if k.startswith('v24_hybrid_')}},'cuda')
    chosen = calibrate(nets,layouts,cfg)
    configs = [(0,0)]+([chosen] if chosen!=(0,0) else [])
    rows = []
    for year in [2019,2020]:
        if year==2020:
            for file,digest in read(TERMINAL/'ready.json')['files'].items():
                assert sha(TERMINAL/file)==digest
        ds = RollingDataset(DATA,cfg,year,terminal=TERMINAL)
        starts = np.arange(0,len(ds.year_hours)-6,6)
        truth = ds.truth()
        for key,ctx in layouts.items():
            for name,net in nets.items():
                base = OUT[year]/key
                file = name+'.npy'
                assert sha(base/file)==read(base/'complete.json')['files'][file]
                ref = np.load(base/file,mmap_mode='r')
                vals = []
                for i in starts:
                    obs,req = ds.observations(int(ds.year_hours[i]),ctx)
                    mu,f,d = predict(net,obs,req,ds)
                    np.testing.assert_allclose(mu,ref[i+6],atol=.001,rtol=0)
                    vals.append((mu[:,[0,6]]-truth[[i,i+6]].T,f,d))
                rows.extend(blocks(ds.geometry[ds.role],*map(np.stack,zip(*vals)),configs,
                                   dict(year=year,layout=key,name=name)))
                del vals
                print(year,key,name,flush=True)
    df = pd.DataFrame(rows)
    original = df[(df.alpha==0)&(df.scale==0)]
    table = original.pivot(index=['year','layout','name','band'],columns='contrast',values='crps')
    table['space_gain'] = (table.independent-table.space+table.time-table.full)/2
    table['time_gain'] = (table.independent-table.time+table.space-table.full)/2
    np.testing.assert_allclose(table.space_gain+table.time_gain,table.independent-table.full)
    prior = pd.read_csv(E.parent/'20261212_frozen_four/contrasts.csv')
    for k,label in [('full','double'),('F6','F6'),('h0','h0')]:
        ref = prior[(prior.model=='rank64')&(prior.test==label)].sort_values(['layout','seed','band'])
        np.testing.assert_allclose(table.loc[2020,k].values,ref.crps.values,atol=1e-5)
    table.to_csv(E/'attribution.csv')
    df.to_csv(E/'distance.csv',index=False)
    write(E/'probability_completion.json',dict(selected=list(map(float,chosen)),groups=len(table),
                                              replay_verified=True,calibration=sha(E/'calibration_lock.json')))


if __name__=='__main__':
    main()
