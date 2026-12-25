"""Location-only sample with fixed enrolment and no wet-delay reader."""
from south import *
from new_sites import META, SOURCES, xyz
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree


def sample(catalogue, key, seed):
    a,b,c,d = BOXES[key]
    area = catalogue[catalogue.lat.between(a,b)&catalogue.lon.between(c,d)]
    f = area[(~area.used) & (area.prior_km>5)].sort_values("station").reset_index(drop=True)
    order=np.random.default_rng(seed).permutation(len(f))
    dist=cdist(xyz(f),xyz(f))
    keep=[]
    for i in order:
        if not keep or dist[i,keep].min() >= 10:
            keep.append(int(i))
    assert len(keep)>=72
    q=f.iloc[keep[:72]].drop(columns=["used"]).copy().reset_index(drop=True)
    q["region"]=key
    q["role"]=["reference"]*48+["query"]*24
    q["fold"]=np.r_[np.tile(np.arange(8),6),np.full(24,-1)]
    x=xyz(q)
    dd=cdist(x,x)
    np.fill_diagonal(dd,np.inf)
    assert dd.min()>=10 and q.prior_km.min()>5 and q.station.is_unique
    detail=dict(seed=seed,box=BOXES[key],eligible_positions=len(area),new_codes=int((~area.used).sum()),
                after_distance=len(f),after_exclusion=len(keep),n_reference=48,n_query=24,
                nearest_old=float(q.prior_km.min()),nearest_pair=float(dd.min()),
                nearest_to_query_km=np.percentile(dd[:48,48:].min(axis=0),[0,25,50,75,100]).tolist(),
                query_height_m=np.percentile(q.height[48:],[0,25,50,75,100]).tolist())
    return q,detail


def source():
    source=SOURCES/"holdings"
    coordinates=SOURCES/"nglllh"
    df=pd.read_csv(source,sep=r"\s+",usecols=list(range(11)),dtype={"Sta":str}).rename(columns={"Sta":"station"})
    info=pd.read_csv(coordinates,sep=r"\s+",names="station lat lon height".split(),dtype={"station":str})
    info.lon=(info.lon+180)%360-180
    a=df[["station","Dtbeg","Dtend","NumSol"]].merge(info,on="station",validate="one_to_one")
    a=a[a.station.str.fullmatch("[A-Z0-9]{4}")&(a.Dtbeg<"2024-01-01")&(a.Dtend>="2026-08-01")&(a.NumSol>=700)].copy()
    prov=[META,H/"station_geometry.csv",H/"sonde_sites.csv",H/"spatial_sites.csv",Z/"queries.csv",US/"20261225_transfer90/sonde_geometry.csv",*[US/("20261225_"+nm)/"sites.csv" for nm in ("transfer90","calendar90","pacific90","recentered_response")]]
    extra=US/"20261225_sonde_matching/pairs.csv"
    credit=US/"20261225_forecast_evidence/station_sources.csv"
    inventory=[pd.read_csv(f,usecols=["station","lat","lon"],dtype={"station":str},keep_default_na=False) for f in prov]
    inventory.append(pd.read_csv(extra,usecols=["receiver","lat","lon"]).dropna().rename(columns={"receiver":"station"}))
    used=pd.concat(inventory,ignore_index=True)
    all_ids=set(used.station)|set(pd.read_csv(credit,dtype={"station":str},keep_default_na=False).station)
    a["prior_km"]=cKDTree(xyz(used)).query(xyz(a))[0]
    a["used"]=a.station.isin(all_ids)
    inputs={f.resolve().relative_to(ROOT).as_posix():digest(f) for f in [source,coordinates,extra,credit,*prov,SA/"protocol.json",Z/"new_sites.py",Path(__file__)]}
    return a,inputs


def run():
    require_open()
    catalogue,inputs=source()
    rows=[]
    result={}
    for i,reg in enumerate(SECTORS):
        df,rec=sample(catalogue,reg,251225100+i)
        rows.append(df)
        result[reg]=rec
        print(reg,rec,flush=True)
    joined=pd.concat(rows,ignore_index=True)
    assert joined.station.is_unique
    table(SA/"locations.csv",joined)
    dump(SA/"catalogue.json",dict(inputs=inputs,selected=digest(SA/"locations.csv"),sectors=result))
    for reg in SECTORS:
        assert all(names(reg,"reference").fold.value_counts()==6)
        assert all(names(reg,"query").fold==-1)


if __name__=="__main__":
    run()
