"""Frozen sampling frame for testing mechanisms identified after the western study."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "20261224_horizon90"
sys.path.insert(0, str(BASE))
from daily import DATA, GF, LAYOUTS, META, OUT, dump, sha, stations
from products import FIRST

ROOT = GF / "transfer90"
SOURCES = ROOT / "source"
REGIONS = ("west", "east", "japan")
YEARS = tuple(range(2017, 2026))
ORIGIN = {"west": -117.5, "east": -80, "japan": 138}
PRIOR = {"west": 2008, "east": 2006, "japan": 2000}
SEED = 20261225
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson"


def projection(region):
    return (f"+proj=lcc +lat_0=37.5 +lon_0={ORIGIN[region]} "
            "+lat_1=30 +lat_2=45 +datum=WGS84 +units=m")


def locations(d, region):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, projection(region), always_xy=True).transform(
        d.lon.values, d.lat.values)
    return np.column_stack([x, y]) / 1000.


def candidates():
    src = OUT / "sources"
    f = pd.read_csv(src / "holdings", sep=r"\s+", usecols=list(range(11)))
    g = pd.read_csv(src / "nglllh", sep=r"\s+", names=["station", "lat", "lon", "height"])
    g["lon"] = (g.lon + 180) % 360 - 180
    f = f.rename(columns={"Sta": "station"})[["station", "Dtbeg", "Dtend", "NumSol"]]
    f = f.merge(g, on="station", validate="one_to_one")
    banned = set(pd.read_csv(META).station) | set(pd.read_csv(DATA / "split.csv").station)
    banned |= set(pd.read_csv(BASE / "spatial_sites.csv").station)
    return f[f.station.str.fullmatch("[A-Z0-9]{4}") & (f.Dtend > "2025-12-01")
             & ~f.station.isin(banned)].sort_values("station").reset_index(drop=True)


def sample(region, allsites, countries, seed):
    import shapely
    from scipy.spatial.distance import cdist

    lat0, lat1, lon0, lon1 = dict(west=(32, 49, -125, -110),
                                east=(34, 45, -88, -72),
                                japan=(31, 45, 130, 146))[region]
    f = allsites[allsites.lat.between(lat0, lat1) & allsites.lon.between(lon0, lon1)].copy()
    nation = "JPN" if region == "japan" else "USA"
    geom = next(row["geometry"] for row in countries["features"]
                if row["properties"]["ADM0_A3"] == nation)
    poly = shapely.from_geojson(json.dumps(geom))
    f = f[shapely.contains_xy(poly, f.lon.values, f.lat.values)].copy()
    before = dict(west=2017, east=2009, japan=2002)[region]
    f = f[(f.Dtbeg < str(before)) & (f.NumSol >= .75 * 365.25 * (2026 - before))]
    f = f.reset_index(drop=True)
    f["region"] = region
    rng = np.random.default_rng(seed)
    if region == "west":
        known = pd.concat([pd.read_csv(DATA / "split.csv"),
                           pd.read_csv(BASE / "spatial_sites.csv")], ignore_index=True)
        d = cdist(locations(f, region), locations(known, region))
        f = f[d.min(1) > 5.0].copy().reset_index(drop=True)
        reference = stations("train").iloc[LAYOUTS[FIRST]]
        ref = locations(reference, region)
    else:
        ref = np.empty((0, 2))
    rng.shuffle(ix := np.arange(len(f)))
    xy = locations(f, region)
    taken = []
    # A geographically dispersed reference design followed by random targets.
    # All selection uses static station locations and archive dates only.
    if region != "west":
        d = np.full(len(f), np.inf)
        for _ in range(88):
            j = ix[np.argmax(d[ix])]
            if d[j] < 12:
                break
            taken.append(int(j))
            d = np.minimum(d, np.linalg.norm(xy - xy[j], axis=1))
        ref = xy[taken].copy()
    nref = len(taken)
    f["nearest_km"] = cdist(xy, ref).min(1)
    for j in ix:
        if j in taken or f.nearest_km.iloc[j] < 5.0:
            continue
        if taken and np.linalg.norm(xy[taken] - xy[j], axis=1).min() < 10:
            continue
        taken.append(int(j))
        if len(taken) - nref == (96 if region == "west" else 64):
            break
    f = f.iloc[taken].copy()
    f["role"] = ["reference"] * nref + ["target"] * (len(taken) - nref)
    f["x"], f["y"] = (xy[taken] * 1000.).T
    assert len(f) - nref >= 25
    return f.sort_values(["role", "station"])


def register():
    import requests

    SOURCES.mkdir(parents=True, exist_ok=True)
    p = SOURCES / "countries"
    if not p.exists():
        response = requests.get(NE, timeout=60)
        response.raise_for_status()
        p.write_bytes(response.content)
    countries = json.loads(p.read_bytes())
    frame = candidates()
    table = pd.concat([sample(k, frame, countries, SEED + j)
                       for j, k in enumerate(REGIONS)], ignore_index=True)
    assert table.station.is_unique
    raw = table.to_csv(index=False, float_format="%.11f", lineterminator="\n")
    path = HERE / "sites.csv"
    if path.exists() and path.read_text() != raw:
        raise ValueError("Updated inventories differ from fixed station list")
    if not path.exists():
        path.write_bytes(raw.encode())
    summary = dict(stations=sha(path), borders=sha(p), country_source=NE, seed=SEED,
                   holdings=sha(OUT / "sources/holdings"), llh=sha(OUT / "sources/nglllh"),
                   exclusion_list=sha(META), counts={})
    for (r, role), part in table.groupby(["region", "role"]):
        a = part.nearest_km
        summary["counts"][f"{r}_{role}"] = dict(n=len(part), median_km=float(a.median()),
              max_km=float(a.max()), min_km=float(a.min()))
    print(summary)
    dump(summary, HERE / "frame.json")


def fixed(region=None, role=None):
    p = HERE / "sites.csv"
    assert sha(p) == json.loads((HERE / "frame.json").read_bytes())["stations"]
    f = pd.read_csv(p, float_precision="round_trip")
    if region:
        f = f[f.region == region]
    if role:
        f = f[f.role == role]
    return f.reset_index(drop=True)


def schedule(role):
    assert role in ("target", "reference")
    for site in fixed(role=role).itertuples():
        years = YEARS if role == "target" else range(PRIOR[site.region], YEARS[-1]+1)
        for year in years:
            yield f"{site.region}_{role}", site.station, year


if __name__ == "__main__":
    register()
