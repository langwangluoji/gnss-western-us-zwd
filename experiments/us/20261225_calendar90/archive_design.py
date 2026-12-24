"""Spatially separated transfer domains for the calendar and dynamical contrasts."""

from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
X = HERE.parent / "20261225_transfer90"
H = HERE.parent / "20261224_horizon90"
sys.path.insert(0, str(X))
from transfer_setup import candidates, ROOT as SECOND
from daily import GF, META, OUT, dump, sha

ROOT = GF / "calendar90"
RAW = Path(os.environ.get("NGL_CALENDAR_CACHE", ROOT / "archives"))
EU = Path("research/europe_transfer_20261126")
STATIONS = HERE / "sites.csv"
META_RECORD = HERE / "geography.json"
AREAS = {
    "plains": (32, 46, -108, -89, ["USA"]),
    "france": (43, 51, -5.3, 8, ["FRA"]),
    "iberia": (35.9, 43.9, -10, 4, ["ESP", "PRT"]),
    "nordic": (54, 68, 4, 31, ["SWE", "NOR", "FIN", "DNK"]),
}
DOMAINS = tuple(AREAS)
ROLES = ("reference", "target")
SEED = 712251
FIRST = 2005
YEARS = tuple(range(2017, 2026))
EXTRA = 2026
REFS = 80
QUERIES = 56
FILES = [
    EU / "stations.csv",
    EU / "stations_proposal_v1.csv",
    META,
    H / "station_geometry.csv",
    H / "spatial_sites.csv",
    H / "sonde_sites.csv",
    X / "sites.csv",
    X / "sonde_geometry.csv",
]


def geo_km(f):
    from pyproj import Transformer

    return (
        np.array(
            Transformer.from_crs(4326, 4978, always_xy=True).transform(
                f.lon.to_numpy(), f.lat.to_numpy(), np.zeros(len(f))
            )
        ).T
        / 1000.0
    )


def past():
    tables = []
    for file in FILES:
        tab = pd.read_csv(file).rename(
            columns={"Latitude": "lat", "Longitude": "lon", "station_phys": "station"}
        )
        tables.append(tab[["station", "lat", "lon"]])
    return pd.concat(tables, ignore_index=True).dropna(subset=["lat", "lon"])


def projection(key):
    lo, hi, w, e, _ = AREAS[key]
    return f"+proj=lcc +lat_0={(lo + hi) / 2} +lon_0={(w + e) / 2} +lat_1={lo + 1} +lat_2={hi - 1} +datum=WGS84 +units=m"


def select(pool, key, idx, countries):
    import shapely
    from pyproj import Transformer

    a, b, c, d, codes = AREAS[key]
    group = pool[pool.lat.between(a, b) & pool.lon.between(c, d)].copy()
    acceptable = np.logical_or.reduce(
        [
            shapely.contains_xy(countries[name], group.lon.values, group.lat.values)
            for name in codes
        ]
    )
    group = group[acceptable].sort_values("station").reset_index(drop=True)
    points = geo_km(group)
    early = (group.Dtbeg < "2011") & (group.NumSol >= 0.68 * 365.25 * 15)
    rng = np.random.default_rng(SEED + idx)
    ids = rng.permutation(len(group))
    ref = ids[early.to_numpy()[ids]]
    nearest = np.full(len(group), np.inf)
    kept = []
    for j in range(REFS):
        k = ref[np.argmax(nearest[ref])]
        assert nearest[k] >= 10.0, (key, j)
        kept.append(k)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[k], axis=1))
    group["nearest_km"] = nearest.copy()
    for k in ids:
        if len(kept) == REFS + QUERIES:
            break
        if nearest[k] < 10.0:
            continue
        kept.append(k)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[k], axis=1))
    assert len(kept) == REFS + QUERIES, (key, len(kept))
    q = group.iloc[kept].copy()
    q["region"] = key
    q["role"] = ["reference"] * REFS + ["target"] * QUERIES
    q["x"], q["y"] = Transformer.from_crs(
        4326, projection(key), always_xy=True
    ).transform(q.lon.values, q.lat.values)
    return q.sort_values(["role", "station"]), dict(
        candidates=len(group), early=int(early.sum()), projection=projection(key)
    )


def inspect_grid(data):
    prior = past()
    assert data.station.is_unique and set(data.station).isdisjoint(prior.station)
    coords = geo_km(data)
    dist = cKDTree(geo_km(prior)).query(coords)[0]
    assert dist.min() >= 8
    spacing = cKDTree(coords).query(coords, k=2)[0][:, 1]
    assert spacing.min() >= 10
    stats = {}
    for domain in DOMAINS:
        sub = data[data.region == domain]
        assert len(sub) == REFS + QUERIES
        ref = sub[sub.role == "reference"]
        target = sub[sub.role == "target"]
        assert len(ref) == REFS and len(target) == QUERIES
        near = cdist(geo_km(target), geo_km(ref)).min(1)
        np.testing.assert_allclose(
            target.nearest_km.values, near, atol=1.0e-6, rtol=0.0
        )
        stats[domain] = dict(
            references=len(ref),
            queries=len(target),
            min_km=near.min(),
            median_km=np.median(near),
            max_km=near.max(),
        )
    return dict(previous_min_km=dist.min(), minimum_km=spacing.min(), regional=stats)


def design():
    import shapely

    sources = SECOND / "source/countries"
    assert sha(sources) == json.loads((X / "frame.json").read_bytes())["borders"]
    polygons = {
        f["properties"]["ADM0_A3"]: shapely.from_geojson(json.dumps(f["geometry"]))
        for f in json.loads(sources.read_bytes())["features"]
        if any(f["properties"]["ADM0_A3"] in v[-1] for v in AREAS.values())
    }
    previous = past()
    f = candidates()
    distance = cKDTree(geo_km(previous)).query(geo_km(f))[0]
    eligible = f[
        (~f.station.isin(previous.station))
        & (distance >= 8)
        & (f.Dtbeg < "2017")
        & (f.NumSol >= 0.68 * 365.25 * 9)
    ].copy()
    areas = []
    params = {}
    for j, key in enumerate(DOMAINS):
        region, params[key] = select(eligible, key, j, polygons)
        areas.append(region)
    combined = pd.concat(areas, ignore_index=True)
    summary = inspect_grid(combined)
    raw = combined.to_csv(
        index=False, float_format="%.10f", lineterminator="\n"
    ).encode()
    if STATIONS.exists():
        assert STATIONS.read_bytes() == raw
    else:
        STATIONS.write_bytes(raw)
    sources = [
        sources,
        *FILES,
        OUT / "sources/holdings",
        OUT / "sources/nglllh",
        HERE / "protocol.json",
    ]
    doc = dict(
        geometry=sha(STATIONS),
        seed=SEED,
        exclusions=len(previous),
        sources={str(i) + "_" + p.name: sha(p) for i, p in enumerate(sources)},
        summary=summary,
        parameters=params,
    )
    if META_RECORD.exists():
        assert json.loads(META_RECORD.read_bytes()) == doc
    else:
        dump(doc, META_RECORD)
    print(summary, flush=True)


def sites(region=None, role=None):
    assert sha(STATIONS) == json.loads(META_RECORD.read_bytes())["geometry"]
    d = pd.read_csv(STATIONS, float_precision="round_trip", dtype={"station": str})
    if region is not None:
        assert region in DOMAINS
        d = d[d.region == region]
    if role is not None:
        assert role in ROLES
        d = d[d.role == role]
    return d.reset_index(drop=True)


def jobs(phase):
    assert phase in ("before", "issues", "targets")
    for r in sites(role="target" if phase == "targets" else "reference").itertuples():
        span = (
            range(max(int(r.Dtbeg[:4]), FIRST), 2017)
            if phase == "before"
            else (*YEARS, EXTRA)
        )
        for y in span:
            yield r.region + "_" + r.role, r.station, y


if __name__ == "__main__":
    design()
    print({k: len(list(jobs(k))) for k in ("before", "issues", "targets")})
