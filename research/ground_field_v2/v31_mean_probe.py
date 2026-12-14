"""CPU residual probes. Use large as argument for the shared terrain imports."""
from research.ground_field_v2.v31_terrain import *
from research.ground_field_v2.v31_calibration import cut
from sklearn.ensemble import HistGradientBoostingRegressor

report = out.with_name("20261214_v31_transfer")
terrain = np.load(cache.parent/"dem_v1/terrain_sidecar.npz")


def features(dev):
    g,t = (dg,td) if dev else (cg,tc)
    role = "dev" if dev else "train"
    side = terrain[role].copy()
    for i in range(3):
        side[~terrain[role+"_support"][:,i],3+6*i:8+6*i]=np.nan
    side = side if dev else side[cal]
    raw = np.load(data/"train.npy",mmap_mode="r")
    result = []
    for key in primary:
        ids = np.array(layouts[key])
        assert set(ids)<=set(split["fit"]) and not set(cal)&set(ids)
        c = geo["train"][ids]
        dist = cdist(g[:,:2],c[:,:2])*1000
        weight = np.exp(-dist/75)
        ix = t[:,None]-hours[0]
        assert ix.min()>=719 and max(t)+6 < (cut+8760 if dev else cut)
        def read(col,lag=0):
            x = raw[ix-lag,ids,col].astype(float)
            return (np.nan_to_num(x)@weight.T)/np.maximum(np.isfinite(x)@weight.T,1e-9)
        shape=(len(t),len(g))
        x=[np.broadcast_to(v,shape) for v in [g[:,2],dist.min(1),g[:,2]-c[dist.argmin(1),2],g[:,5],g[:,-1]]]
        for col in [0,1,2]:
            curr=read(col)
            x.extend([curr,curr-read(col,6),curr-read(col,24)])
        x.extend(np.broadcast_to(side[:,j],shape) for j in [5,6,11,12,17,18])
        for lag in [48,168,360,696]:
            x.append(read(0)-read(0,lag))
        result.append(np.stack(x,-1))
    return np.stack(result).reshape(-1,len(x))


def main():
    X,Y=features(False),features(True)
    rows=[]
    for seed in seeds:
        train=np.stack([errors(seed,k,False) for k in primary])
        dev=np.stack([errors(seed,k,True) for k in primary]).astype(float)
        for h in (0,6):
            y=train[...,h].ravel()
            mask=np.isfinite(y)
            for name,cols in [('Space',[]),('Z',list(range(8))),('ZT',list(range(11))),
                             ('ZTP',list(range(14))),('ZTP_DEM',list(range(20))),
                             ('ZTP_hist',list(range(14))+list(range(20,24)))]:
                e=dev[...,h].copy()
                if cols:
                    model=HistGradientBoostingRegressor(learning_rate=.06,max_iter=80,
                        max_leaf_nodes=12,min_samples_leaf=200,l2_regularization=10,
                        early_stopping=False,random_state=31)
                    model.fit(X[mask][:,cols],y[mask])
                    e-=model.predict(Y[:,cols]).reshape(e.shape)
                for r in [0,10,50]:
                    i,j,d=pairs(dg,r)
                    v=e[:,:,i]-e[:,:,j] if r else e
                    sq=np.nansum(v*v,(0,1))
                    n=np.isfinite(v).sum((0,1))
                    rows.append(dict(seed=seed,h=h,model=name,radius=r,
                        macro=np.sqrt(sq[n>0]/n[n>0]).mean(),rmse=np.sqrt(sq.sum()/n.sum())))
    frame=pd.DataFrame(rows)
    frame.to_csv(report/"probe.csv",index=False)
    print(frame.groupby(["h","model","radius"]).macro.mean().unstack().round(4))


if __name__=="__main__":
    with threadpool_limits(3):
        main()
