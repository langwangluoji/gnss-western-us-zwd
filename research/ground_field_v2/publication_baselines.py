"""Finite publication baselines: causal features and observation-target kriging."""
import warnings
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist

LAGS=(0,1,6,24,72,167)
WINDOWS=(24,72,168)
RADII=(50,100,200,400)
BASE_FEATURES=17
CHANNEL_FEATURES=135


def guard_context(context,query,groups,fit):
    if not set(context)<=set(fit):raise ValueError('Condition outside fit pool')
    if np.intersect1d(np.asarray(groups)[context],np.asarray(groups)[query]).size:
        raise ValueError('Condition/query physical group overlap')


def feature_names():
    base=[f'geometry_{i}' for i in range(8)]+['annual_sin','annual_cos','semiannual_sin','semiannual_cos','diurnal_sin','diurnal_cos','nearest_km','nearest_dz_km','density']
    for variable in ('zwd','temperature','pressure'):
        for history in [f'lag{x}' for x in LAGS]+[f'mean{x}' for x in WINDOWS]:
            for scale in [f'r{x}' for x in RADII]+['knn8']:
                base.extend(f'{variable}_{history}_{scale}_{s}' for s in ('mean','std','support'))
    return base


def make_features(train,pos,context,geometry,qgeo,issue):
    if pos<167:raise ValueError('Incomplete causal history')
    context=np.asarray(context,dtype=int);qgeo=np.asarray(qgeo);q=len(qgeo)
    raw=np.asarray(train[pos-167:pos+1][:,context,:3],dtype='f8')
    if raw.shape[0]!=168 or not len(context):raise ValueError('History/context shape')
    distance=cdist(qgeo[:,:2],np.asarray(geometry)[context,:2])*1000
    weights=[np.exp(-.5*(distance/r)**2) for r in RADII]
    k=min(8,len(context));indices=np.argsort(distance,axis=1,kind='stable')[:,:k]
    knn=np.zeros_like(distance);np.put_along_axis(knn,indices,1/(1+np.take_along_axis(distance,indices,axis=1)**2),axis=1)
    weights=np.stack(weights+[knn]);weights/=np.maximum(weights.sum(-1,keepdims=True),1e-100)
    histories=[raw[-1-lag] for lag in LAGS]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        histories.extend(np.nanmean(raw[-window:],axis=0) for window in WINDOWS)
    values=np.stack(histories,axis=1);valid=np.isfinite(values);safe=np.where(valid,values,0)
    den=np.einsum('sqc,chw->qwhs',weights,valid.astype('f8'),optimize=True)
    num=np.einsum('sqc,chw->qwhs',weights,safe,optimize=True)
    square=np.einsum('sqc,chw->qwhs',weights,safe*safe,optimize=True)
    mean=np.divide(num,den,out=np.full_like(num,np.nan),where=den>1e-12)
    variance=np.divide(square,den,out=np.full_like(num,np.nan),where=den>1e-12)-mean*mean
    stats=np.stack([mean,np.sqrt(np.maximum(variance,0)),den],axis=-1).reshape(q,-1)
    annual=2*np.pi*issue/(365.25*24);day=2*np.pi*issue/24
    clock=np.broadcast_to([np.sin(annual),np.cos(annual),np.sin(2*annual),np.cos(2*annual),np.sin(day),np.cos(day)],(q,6))
    active=np.isfinite(raw[:,:,0]).any(0);d=np.where(active[None],distance,np.inf);ix=d.argmin(1)
    nearest=d[np.arange(q),ix];height=abs(qgeo[:,2]-np.asarray(geometry)[context[ix],2])*3
    nearest=np.where(np.isfinite(nearest),nearest,np.nan);height=np.where(active.any(),height,np.nan)
    return np.c_[qgeo,clock,nearest,height,np.full(q,active.sum()/908),stats].astype('f4')


def trend_features(geometry,hour):
    geometry=np.asarray(geometry);season=2*np.pi*np.asarray(hour)/(365.25*24)
    return np.stack(np.broadcast_arrays(np.ones(geometry.shape[:-1]),geometry[...,2],np.sin(season),np.cos(season),np.sin(2*season),np.cos(2*season)),axis=-1)


def correlation(distance,parameters):
    r=np.asarray(distance)/parameters['range_km']
    if parameters['family']=='exponential':return np.exp(-r)
    if parameters['family']=='matern32':
        r=np.sqrt(3)*r;return (1+r)*np.exp(-r)
    raise ValueError('Unknown frozen covariance family')


def kriging_operator(xy,queries,parameters):
    """Query observation error covariance, including unknown constant correction."""
    xy=np.asarray(xy);queries=np.asarray(queries);q=len(queries)
    sill=parameters['sill'];nugget=parameters['nugget']
    qq=sill*correlation(cdist(queries,queries),parameters)+nugget*np.eye(q)
    if not len(xy):return np.zeros((q,0)),qq
    cc=sill*correlation(cdist(xy,xy),parameters)+(nugget+sill*1e-10)*np.eye(len(xy))
    qc=sill*correlation(cdist(queries,xy),parameters)
    factor=cho_factor(cc,lower=True,check_finite=True);sol=cho_solve(factor,qc.T)
    one=cho_solve(factor,np.ones(len(xy)));t=1-sol.sum(0)
    weights=sol.T+np.outer(t,one)/one.sum()
    cov=qq-qc@sol+np.outer(t,t)/one.sum();cov=(cov+cov.T)/2
    if not np.isfinite(cov).all() or np.diag(cov).min()<=0:raise FloatingPointError('Invalid kriging covariance')
    return weights,cov


def kriging(xy,values,queries,parameters):
    w,cov=kriging_operator(xy,queries,parameters)
    return w@values,cov
