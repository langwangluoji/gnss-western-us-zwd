"""GPT3 1-degree wet parameters, following TU Wien gpt3_1.m (Landskron/Boehm).

Official source/grid kept local with hashes. Returns ZWD in mm, no fitted inputs.
"""
import numpy as np


def askne_wet(e,tm,la):
    # Official asknewet.m: e hPa, Tm K, lambda dimensionless, output m -> mm.
    k2prime=64.79-77.604*18.0152/28.9644
    return 1e-6*(k2prime+377600/np.asarray(tm))*(8.3143/.028965)/(9.80665*(np.asarray(la)+1))*np.asarray(e)*1000


class GPT3:
    def __init__(self,grid):
        self.grid=np.asarray(grid,dtype='f8')
        if self.grid.shape!=(64800,64) or not np.isfinite(self.grid).all():raise ValueError('Official 1deg grid shape/values')

    def parameters(self,hours,latitude,longitude,height):
        hours=np.asarray(hours,dtype='i8').reshape(-1);lat=np.asarray(latitude);lon=np.asarray(longitude)%360;h=np.asarray(height)
        dates=hours.astype('datetime64[h]');starts=dates.astype('datetime64[Y]').astype('datetime64[h]').astype('i8')
        doy=(hours-starts)/24+1;angle=doy/365.25*2*np.pi
        season=np.stack([np.ones_like(angle),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)],-1)
        pod=90-lat;ip=np.minimum(np.floor(pod).astype(int),179);il=np.floor(lon).astype(int)%360
        dp=pod-(ip+.5);dl=lon-(il+.5);ip2=np.clip(ip+np.sign(dp).astype(int),0,179);il2=(il+np.sign(dl).astype(int))%360
        indices=np.stack([ip*360+il,ip2*360+il,ip*360+il2,ip2*360+il2],-1)
        ap=abs(dp);al=abs(dl);weights=np.stack([(1-ap)*(1-al),ap*(1-al),(1-ap)*al,ap*al],-1)
        poles=(pod<=.5)|(pod>=179.5);weights[poles]=[1,0,0,0]
        grid=self.grid[indices]
        def seasonal(start,scale=1):return np.einsum('tf,qkf->tqk',season,grid[:,:,start:start+5])*scale
        p0=seasonal(2);t0=seasonal(7);humidity=seasonal(12,.001)
        red=h[:,None]-grid[:,:,22]-grid[:,:,23];tv=t0*(1+.6077*humidity)
        ratio=np.exp(-9.80665*.028965/(8.3143*tv)*red[None])
        la=seasonal(34);tm=seasonal(39)
        e0=humidity*p0/(.622+.378*humidity)/100;vapor=e0*ratio**(la+1)
        return tuple(np.einsum('tqk,qk->tq',v,weights) for v in (vapor,tm,la))

    def predict(self,hours,latitude,longitude,height):
        return askne_wet(*self.parameters(hours,latitude,longitude,height))
