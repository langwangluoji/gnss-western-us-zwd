"""Fit distance-only correlations on calibration sites with the same A10 marginals."""
from research.ground_field_v2.v31_transfer import *
from scipy.optimize import minimize


def fit_stationary(e,sd):
    i,j,d=pairs(cg,50)
    K=np.exp(-d[:,None]/ranges)
    # Fit standardized pair variance per lead, using only the calibration records.
    v=sd[:,:,i]**2+sd[:,:,j]**2
    x=2*sd[:,:,i]*sd[:,:,j]/v
    y=1-(e[:,:,i]-e[:,:,j])**2/v
    xx=np.where(np.isfinite(y),x*x,0).sum((0,1))
    xy=np.nansum(x*y,(0,1))
    result=[]
    for h in range(7):
        M=K.T@(xx[:,h,None]*K)/xx[:,h].sum()
        b=K.T@xy[:,h]/xx[:,h].sum()
        opt=minimize(lambda a:a@M@a-2*a@b,np.full(4,.2),method="SLSQP",
            bounds=[(0,1)]*4,constraints=[dict(type='ineq',fun=lambda a:.999-a.sum())],
            options=dict(ftol=1e-12))
        assert opt.success
        result.append(opt.x)
    return np.stack(result).T


def run_matched():
    rows, coefs, paired=[],[],[]
    pc,pd0=pack(primary,cg,tc),pack(primary,dg,td)
    for seed in seeds:
        ec=np.stack([errors(seed,k,False) for k in primary]).astype(float)
        e=np.stack([errors(seed,k,True) for k in primary]).astype(float)
        store={}
        for fold in range(6):
            net=Head(10).cuda().eval()
            net.load_state_dict(torch.load(weights/str(seed)/f"fold{fold}_arm10.pt",map_location="cpu",weights_only=True))
            C=infer(net,pc,ec.shape)
            W=fit_stationary(ec,np.linalg.norm(C[...,:5],axis=-1))
            for h in range(7):
                coefs.append([seed,fold,h,*W[:,h]])
            A=infer(net,pd0,e.shape)
            v=(A[...,:5].astype(float)**2).sum(-1)
            for radius in [10,50]:
                i,j,d=pairs(dg,radius)
                x=e[:,:,i]-e[:,:,j]
                u,w=A[...,8][:,:,i],A[...,8][:,:,j]
                r=(u*u+w*w)/2
                cov=sum(A[...,m][:,:,i]*A[...,m][:,:,j]*u*w/r*
                    np.exp(-d[:,None]/(ell*np.sqrt(r))) for m,ell in enumerate(ranges))
                stationary=np.sqrt(v[:,:,i]*v[:,:,j])*(np.exp(-d[:,None]/ranges)@W)
                for label,c in [('fixed',stationary),('dynamic',cov)]:
                    sd=np.sqrt((v[:,:,i]+v[:,:,j]-2*c).clip(.0001))
                    z=crps(x,sd)
                    store[label,radius]=store.get((label,radius),0)+z/6
                    for h in range(7):
                        rows.append([seed,fold,radius,label,h,np.nanmean(z[...,h])])
        for key,val in store.items():
            reps[key].append((np.nansum(val,0),np.isfinite(val).sum(0)))
        for radius in [10,50]:
            i,j,d=pairs(dg,radius)
            a,b=e[:,:,i],e[:,:,j]
            both=np.isfinite((a[...,0]+b[...,0])+(a[...,6]+b[...,6]))
            for h in [0,6]:
                x,y=a[...,h][both],b[...,h][both]
                paired.append([seed,radius,h,len(x),np.mean(((x+y)/2)**2),np.mean((x-y)**2),
                               np.corrcoef(x,y)[0,1]])
    i,j,d=pairs(dg,50)
    group=np.floor((dg[i,:2]+dg[j,:2])*5).astype(int)
    rng=np.random.default_rng(414)
    summaries=[]
    for tag,mask in [('0-10',d<10),('10-50',d>=10)]:
        num=np.stack([a[0][:,mask]-b[0][:,mask] for a,b in zip(reps["dynamic",50],reps["fixed",50])])
        den=np.stack([a[1][:,mask] for a in reps["dynamic",50]])
        valid=den.sum((0,1,3))>0
        num,den=num[:,:,valid],den[:,:,valid]
        _,ix=np.unique(group[mask][valid],axis=0,return_inverse=True)
        ix=ix.ravel()
        ng=ix.max()+1
        n=den.sum((0,1,3))
        wins=(num.sum((0,1,3))<0)
        def delta(w):
            return ((w@num.sum(1))/(w@den.sum(1))).mean((0,2))
        cells=rng.multinomial(ng,np.ones(ng)/ng,2000)[:,ix]
        omit=delta(1-np.eye(ng)[ix].T)
        samples=delta(cells)
        summaries.append(dict(km=tag,pairs=len(n),groups=ng,improved=wins.sum(),
            delta=delta(np.ones((1,len(n))))[0],space_lo=np.quantile(samples,.025),
            space_hi=np.quantile(samples,.975),omit_min=omit.min(),omit_max=omit.max()))
    pd.DataFrame(summaries).to_csv(report/"bands.csv",index=False)
    for name,rows0,cols in [('fixed',rows,'seed fold radius model h crps'),
        ('kernels',coefs,'seed fold h km10 km30 km100 km300'),
        ('paired',paired,'seed radius h n common_ms relative_ms corr')]:
        pd.DataFrame(rows0,columns=cols.split()).to_csv(report/(name+'.csv'),index=False)
    v31_signal.dest=report
    # Single-site marginals match exactly, so their paired differences are zero.
    for label in ['fixed','dynamic']:
        reps[label,0]=reps_placeholder
    v31_signal.bootstrap(reps,[('dynamic','fixed')],file='fixed_intervals.csv')


if __name__=='__main__':
    with threadpool_limits(2):
        reps_placeholder=[]
        for seed in seeds:
            e=np.stack([errors(seed,k,True) for k in primary])
            reps_placeholder.append((np.zeros(e.shape[1:]),np.isfinite(e).sum(0)))
        run_matched()
