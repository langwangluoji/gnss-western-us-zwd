"""Synthetic and paired checks for evolution_probe.py, run after both screens."""
import torch
import pandas as pd
from evolution_probe import transport, out

xy = torch.cartesian_prod(*[torch.tensor([-30., -10., 10., 30.])]*2)[None]
t = torch.arange(13.)[:, None]
for velocity in [-10., 10., 0.]:
    z = 80 + .1 * (xy[...,0] - velocity*t)
    f = transport(z[None], xy)
    rate = 3*f[0,-1,-1]
    print(velocity,rate.item())
    assert abs(rate+.1*velocity)<.15
    assert torch.allclose(f, transport(z[None].flip(-1),xy.flip(1)),atol=1e-5)
    assert torch.isfinite(transport(z[None]*float('nan'),xy)).all()
for name in ('scores','anomaly'):
    d = pd.read_csv(out/f'{name}.csv')
    assert len(d)==48 and not d.duplicated(['seed','layout','model']).any()
    assert d.groupby(['seed','layout']).h0.nunique().max()==1
    p = d.pivot(index=['seed','layout'], columns='model',values='h6')
    assert abs(p.Space.mean()-14.1976)<.0001
    print(name,p.mean().round(4), (p.lt(p.Space,axis=0)).sum())
