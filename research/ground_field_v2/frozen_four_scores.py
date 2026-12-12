"""Arrival order, calibrated pair contrasts and tail risk."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from research.ground_field_v2.frozen_four import (
    START, DEST, DATA, CACHE, OUT, TERMINAL, sha, read)
from research.ground_field_v2.rolling import gaussian_crps


def triangles(g):
    xy = g[:,:2].astype(float)*1000
    z = g[:,2]*3000
    dist = cdist(xy,xy)
    options = {tuple(sorted([i,j,k])) for i,row in enumerate(dist)
               for j,k in combinations(np.argsort(row)[1:9],2)}
    out = []
    for idx in sorted(options):
        pts = xy[list(idx)]
        sides = np.sort(cdist(pts,pts)[np.triu_indices(3,1)])
        a,b,c = sides
        if a>=10 and c<=150 and np.ptp(z[list(idx)])<=300 and (
                b*b+c*c-a*a)/(2*b*c)<=np.cos(np.deg2rad(20)):
            out.append(idx)
    return np.array(out),xy


def arrivals(y,geo):
    tri,xy = triangles(geo)
    net = y[:,:,-1]-y[:,:,0]
    ok = np.isfinite(y).all(2)[:,tri].all(2)
    inc = net[:,tri]
    i,j = np.where(ok & ((inc>10).all(2) | (inc< -10).all(2)))
    stations = tri[j]
    sign = np.sign(net[i,stations[:,0]])
    pts = xy[stations]
    inv = np.linalg.inv(pts[:,1:]-pts[:,:1])

    def detect(m):
        v = m[i[:,None],stations]
        hits = (v-v[:,:,:1])*sign[:,None,None]>=5
        time = hits.argmax(2)
        vec = np.einsum('nij,nj->ni',inv,time[:,1:]-time[:,:1])
        passed = ((v[:,:,6]-v[:,:,0])*sign[:,None]>0).all(1)
        return vec,time,passed & hits.any(2).all(1) & (np.ptp(time,axis=1)>0)

    actual,time,seen = detect(y)
    keep = seen & (np.diff(np.sort(time,axis=1),axis=1)>0).all(1)
    def score(m):
        vec,_,valid = detect(m)
        good = keep & valid
        x,w = actual[good],vec[good]
        angles = np.degrees(np.arctan2(abs(x[:,0]*w[:,1]-x[:,1]*w[:,0]),(x*w).sum(1)))
        return dict(candidates=len(tri),triangles=len(np.unique(j[keep])),windows=len(np.unique(i[keep])),
                    events=keep.sum(),detected=good.sum(),rate=good.sum()/keep.sum(),
                    median_deg=np.median(angles) if len(x) else np.nan,
                    hit45=(angles<=45).sum()/keep.sum())
    return score


def metrics(err,v,mask):
    good = mask & np.isfinite(err)
    e = err[good].astype(float)
    sd = np.sqrt(v[good].astype(float))
    assert len(e) and np.isfinite(sd).all() and sd.min()>0
    z = e/sd
    return dict(n=len(e),zmean=z.mean(),zstd=z.std(),coverage=(abs(z)<=1.644853627).mean(),
                width=3.289707254*sd.mean(),crps=gaussian_crps(e,sd).mean(),
                rms_sd=np.mean(sd**2)**.5,rmse=np.mean(e**2)**.5)


def main():
    geo = np.load(DATA/'geometry.npz')['test']
    truth = np.load(TERMINAL/'test_2020_targets.npy')[:,:,0]
    y = np.stack([truth[START+h] for h in range(7)],axis=-1)
    score = arrivals(y,geo)
    dy = y[:,:,6]-y[:,:,0]
    directions,contrasts,risk = [],[],[]
    for row in read(DEST/'replay.json'):
        layout,name = row['layout'],row['name']
        seed = name[-2:]
        meta = dict(layout=layout,seed=seed)
        folder = DATA.parent/'publication_package1/evaluation2020'/layout
        old = OUT[2020]/layout
        receipt = read(folder/'complete.json')
        a,b,bins = [np.asarray(receipt[k]) for k in ['pair_a','pair_b','pair_strata']]
        for k in ['pair_a','pair_b','pair_strata']:
            assert receipt[k]==read(old/'complete.json')[k]

        def load(directory,key,digest):
            file = directory/(key+'.npy')
            assert sha(file)==digest
            return np.load(file,mmap_mode='r')[START+6]

        def baseline(key):
            return load(folder,key,receipt['files'][key+'.npy'])

        m = load(old,name,row['mean_sha256'])
        for model,pred in [('hybrid',m),('tree',baseline('xgb_zwd_'+seed))]:
            directions.append(dict(meta,model=model,**score(pred)))
        file = CACHE/f'{layout}_{name}.npz'
        assert sha(file)==row['sha256']
        with np.load(file) as z:
            v,s,t = z['marginal'],z['single'],z['double']
        e = (m-y)[:,:,[0,6]]
        diff = e[:,a]-e[:,b]
        independent = v[:,a]+v[:,b]
        kr = baseline('kriging_h')[:,:,0]-y[:,:,0]
        kv = baseline('kriging_pair_variance')
        tests = [('h0',diff[:,:,0],s[:,:,0],independent[:,:,0]),
                 ('F6',diff[:,:,1],s[:,:,1],independent[:,:,1]),
                 ('double',diff[:,:,1]-diff[:,:,0],t,independent.sum(2))]
        for label,err,joint,diag in tests:
            for i,band in enumerate(['0-50','50-150','150-300','300+']):
                mask = bins==i
                cases = [('rank64',err,joint),('diagonal',err,diag)]
                if label=='h0' and seed=='17':
                    cases.append(('kriging',kr[:,a]-kr[:,b],kv))
                for model,error,variance in cases:
                    contrasts.append(dict(layout=layout,seed=seed if model!='kriging' else 'fixed',
                                          band=band,test=label,model=model,**metrics(error,variance,mask)))
        sig = np.sqrt(v[:,:,1])
        quartile = np.searchsorted(np.quantile(sig,[.25,.5,.75]),sig)
        masks = {'stable':abs(dy)<=5,'moderate':(abs(dy)>5)&(abs(dy)<=15),
                 'wet':dy>15,'dry':dy< -15,'all':np.isfinite(dy)}
        masks.update({f'Q{i+1}':quartile==i for i in range(4)})
        for label,mask in masks.items():
            risk.append(dict(meta,event=label,**metrics(e[:,:,1],v[:,:,1],mask)))
    for filename,rows in [('arrival',directions),('contrasts',contrasts),('risk',risk)]:
        pd.DataFrame(rows).to_csv(DEST/(filename+'.csv'),index=False,float_format='%.9g')


if __name__=='__main__':
    main()
