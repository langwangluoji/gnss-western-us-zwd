"""Seasonal fields use only fixed station coordinates and the calendar."""
from pathlib import Path
import sys
import hashlib
import json
from types import ModuleType
import numpy as np
import torch as t

HERE = Path(__file__).resolve().parent
US = HERE.parent
ARCH = US / "20261227_architecture_refinement"
ROOT = HERE.parents[2]
DATA = ROOT / "artifacts/ground_field_v2/data_v1"
OUT = DATA.parent / "gpt3_field"
for p in [ARCH, US/"20261225_field_learning", US/"20261227_zwd_baselines"]:
    sys.path.insert(0,str(p))
from gpt3_baseline import DEFAULT_GRID, GRID_SHA256, predict
from portable import collect
from domain import digest, dump, read, table

START = 403224
STOP = 438288


def daily(lat, lon, h):
    """Year 2016 provides all 366 possible calendar day numbers."""
    jan = int((np.datetime64("2016-01-01")-np.datetime64("1858-11-17"))/np.timedelta64(1,"D"))
    return predict(DEFAULT_GRID, lat, lon, h, jan + np.arange(366)[:,None])["gpt3_mm"]


def number(hours):
    day = np.asarray(hours).astype("datetime64[h]").astype("datetime64[D]")
    return (day-day.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64)


def prepare():
    import pandas as pd
    OUT.mkdir(exist_ok=True,parents=True)
    assert digest(DEFAULT_GRID)==GRID_SHA256
    data = read(DATA/"contract.json")["files"]
    for name in ("geometry.npz","split.csv","hours.npy"):
        assert digest(DATA/name)==data[name]
    df = pd.read_csv(DATA/"split.csv",dtype={"station":str})
    with np.load(DATA/"geometry.npz") as geo:
        pos = np.concatenate([geo[k] for k in ("train","dev")]).astype(np.float32)
        rows = pd.concat([df[df.role==k] for k in ("train","dev")],ignore_index=True)
        np.testing.assert_array_equal(rows.station, np.r_[geo["train_ids"],geo["dev_ids"]])
    np.testing.assert_allclose(pos[:,2]*3000, rows.height, atol=.002)
    field = daily(*[rows[c].to_numpy() for c in ["lat","lon","height"]]).astype(np.float32)
    assert field.shape==(366,1251) and np.isfinite(field).all() and field.min()>0
    dates = np.load(DATA/"hours.npy")
    np.testing.assert_array_equal(dates,np.arange(START, STOP))
    return pos, field, number(dates)


def key(g):
    # Exact three-coordinate lookup. No station identity is passed to the network.
    x,y,h = g[...,0].double(),g[...,1].double(),g[...,2].double()
    return x + 2*y + 4*h


class Calendar:
    def __init__(self, pos, field, day, device):
        g=t.as_tensor(pos,dtype=t.float32,device=device)
        keys,order=key(g).sort()
        assert (keys[1:]>keys[:-1]).all()
        self.keys,self.pos=keys,g[order,:3]
        self.field=t.as_tensor(field,device=device)[:,order].contiguous()
        self.day=t.as_tensor(day,device=device)

    def __call__(self, geo, hour):
        ix=t.searchsorted(self.keys,key(geo)).clamp_max(len(self.keys)-1)
        row=hour-START
        matched=(geo[...,:3]==self.pos[ix]).all(-1)
        valid=matched & (row>=0) & (row<len(self.day))
        value=self.field[self.day[row.clamp(0,len(self.day)-1)],ix]
        return value.masked_fill(~valid,t.nan)


def transport(lifted, factor, br, bq, alpha):
    return lifted + alpha * (bq[...,None]-br*factor)/45


def export():
    base=collect()
    before=b"        lag = gather(dz, idx).transpose(2, 3)"
    assert base.count(before)==1
    hook=b"""        factor = t.exp((edge[..., 2] / gather(s, idx).squeeze(-1)).clamp(-1, 1))
        br = self.calendar(g, issue[:, None] - age)
        bq = self.calendar(q, issue[:, None])
        lifted = transport(lifted, factor, gather(br, idx), bq, self.gain())
"""
    return base.replace(before,hook+before)


source=export()
core_sha256=hashlib.sha256(source).hexdigest()
core=ModuleType("seasonal_core")
core.transport=transport
exec(compile(source,"<seasonal_core>","exec"),core.__dict__)


class Seasonal(core.Experiment):
    def __init__(self, calendar, override=None):
        super().__init__("111")
        self.calendar=calendar
        self.strength=t.nn.Parameter(t.zeros(()))
        self.override=override

    def gain(self):
        return self.strength.tanh() if self.override is None else self.override
