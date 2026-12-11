"""Streaming analytic Gaussian scores; fixed geometric station-pair panel."""
import numpy as np
import torch
from scipy.special import ndtr,ndtri
from gnss_field.ground_field.model import gaussian_nll
from research.ground_field_v2.rolling import gaussian_crps
from research.ground_field_v2.v22_evaluate import energy_score


def pair_panel(geometry,seed=20261211):
    a,b=np.triu_indices(len(geometry),1)
    distance=np.linalg.norm(geometry[a,:2]-geometry[b,:2],axis=-1)*1000
    strata=np.digitize(distance,[50,150,300]);rng=np.random.default_rng(seed);chosen=[]
    for k in range(4):
        ix=np.flatnonzero(strata==k);chosen.extend(rng.choice(ix,min(128,len(ix)),replace=False).tolist())
    chosen=np.asarray(chosen,dtype=int)
    return a[chosen],b[chosen],strata[chosen]


class ProbabilityAccumulator:
    def __init__(self,n,q,pairs):
        self.a,self.b,self.strata=pairs
        self.data={'point_sum':np.zeros((q,7)), 'point_count':np.zeros((q,7)),
            'coverage_sum':np.zeros((4,q,7)),'width_sum':np.zeros((4,q,7)),
            'negative_sum':np.zeros((q,7)),'negative_count':np.zeros((q,7)),
            'dry_negative_sum':np.zeros((q,7)),'dry_count':np.zeros((q,7)),
            'pair_sum':np.zeros((len(self.a),7)),'pair_count':np.zeros((len(self.a),7)),
            'increment_sum':np.zeros((q,6)),'increment_count':np.zeros((q,6)),
            'time':np.full((n,7,6),np.nan),'time_count':np.zeros((n,7,6)),'nll':np.full(n,np.nan),'energy':np.full(n,np.nan)}

    def update(self,i,mu,f,d,y,mask,valid_time,es_seed=None):
        # Inputs in mm. Joint score covers the principal submatrix of valid keys.
        q=len(y);factor=f.reshape(q,7,-1);diag=d.reshape(q,7)
        variance=(factor*factor).sum(-1)+diag*diag;std=np.sqrt(variance);err=mu-y
        scores=gaussian_crps(err,std);safe=np.where(mask,scores,0)
        self.data['point_sum']+=safe;self.data['point_count']+=mask
        for h in range(7):
            if mask[:,h].any():self.data['time'][i,h,0]=scores[:,h][mask[:,h]].mean()
            self.data['time_count'][i,h,0]=mask[:,h].sum()
        for k,level in enumerate((.5,.8,.9,.95)):
            z=ndtri((1+level)/2)
            self.data['coverage_sum'][k]+=mask&(abs(err)<=z*std)
            self.data['width_sum'][k]+=np.where(mask,2*z*std,0)
        neg=ndtr(-mu/std);full=np.broadcast_to(valid_time,(q,7));dry=mask&(y<20)
        self.data['negative_sum']+=np.where(full,neg,0);self.data['negative_count']+=full
        self.data['dry_negative_sum']+=np.where(dry,neg,0);self.data['dry_count']+=dry
        a,b=self.a,self.b
        pairvar=((factor[a]-factor[b])**2).sum(-1)+diag[a]**2+diag[b]**2
        ps=gaussian_crps(err[a]-err[b],np.sqrt(pairvar));pm=mask[a]&mask[b]
        self.data['pair_sum']+=np.where(pm,ps,0);self.data['pair_count']+=pm
        for k in range(4):
            use=self.strata==k
            for h in range(7):
                v=pm[use,h]
                if v.any():self.data['time'][i,h,k+1]=ps[use,h][v].mean()
                self.data['time_count'][i,h,k+1]=v.sum()
        incvar=((factor[:,1:]-factor[:,:-1])**2).sum(-1)+diag[:,1:]**2+diag[:,:-1]**2
        inc=gaussian_crps(err[:,1:]-err[:,:-1],np.sqrt(incvar));im=mask[:,1:]&mask[:,:-1]
        self.data['increment_sum']+=np.where(im,inc,0);self.data['increment_count']+=im
        for h in range(6):
            if im[:,h].any():self.data['time'][i,h,5]=inc[:,h][im[:,h]].mean()
            self.data['time_count'][i,h,5]=im[:,h].sum()
        if mask.any() and i>=6:
            device='cuda' if torch.cuda.is_available() else 'cpu'
            ff=torch.as_tensor(f[None],device=device,dtype=torch.float64);dd=torch.as_tensor(d[None],device=device,dtype=torch.float64)
            ee=torch.as_tensor(np.nan_to_num(err).reshape(1,-1),device=device,dtype=torch.float64)
            mm=torch.as_tensor(mask.reshape(1,-1),device=device)
            self.data['nll'][i]=float(gaussian_nll(ee,ff,dd,torch.zeros_like(ee),mm)) if np.any(f) else float((.5*(ee[mm]/dd[mm])**2+torch.log(dd[mm])+.5*np.log(2*np.pi)).mean())
            if es_seed is not None:self.data['energy'][i]=energy_score(ee[0].float(),ff[0].float(),dd[0].float(),mm[0],es_seed,64)

    def report(self):
        x=self.data
        def ratio(s,c):return float(np.sum(s)/np.sum(c)) if np.sum(c)>0 else None
        out={'by_lead':{},'pair_panel_size':len(self.a),'pair_bins_km':['0-50','50-150','150-300','300+'],
            'nll_per_coordinate':float(np.nanmean(x['nll'])),'fair_ES_rms_mm':float(np.nanmean(x['energy'])),
            'ES_origins':int(np.isfinite(x['energy']).sum()),'increment_CRPS_mm':ratio(x['increment_sum'],x['increment_count']),
            'negative_probability_all_coordinates':ratio(x['negative_sum'],x['negative_count']),
            'negative_probability_observed_dry_lt20':ratio(x['dry_negative_sum'],x['dry_count'])}
        for h in range(7):
            row={'crps_mm':ratio(x['point_sum'][:,h],x['point_count'][:,h]),'intervals':{},'pair_CRPS_mm':{}}
            for k,level in enumerate((.5,.8,.9,.95)):
                row['intervals'][str(level)]={'coverage':ratio(x['coverage_sum'][k,:,h],x['point_count'][:,h]),'width_mm':ratio(x['width_sum'][k,:,h],x['point_count'][:,h])}
            for k in range(4):
                use=self.strata==k;row['pair_CRPS_mm'][str(k)]=ratio(x['pair_sum'][use,h],x['pair_count'][use,h])
            out['by_lead'][str(h)]=row
        return out
