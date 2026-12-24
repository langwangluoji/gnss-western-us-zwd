"""Select new locations by static metadata only and keep the two original reference frames."""

import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
C = HERE.parent / "20261225_calendar90"
sys.path.insert(0, str(C))
from archive_design import H, X, SECOND, OUT, GF, META, FILES, geo_km, sha, dump
from observations import frame
from daily import timeidx

RAW = Path(os.environ.get("NGL_PACIFIC_CACHE", GF / "pacific90/raw"))
ROOT = GF / "pacific90"
SITES = HERE / "sites.csv"
META_FILE = HERE / "geography.json"
PERIOD = tuple(range(2017, 2026))
STOP = "2026-04-01"
AREAS = {
    "west": ("USA", 32, 49, -125, -110),
    "japan": ("JPN", 31, 45, 130, 146),
    "zealand": ("NZL", -47, -34, 166, 179),
    "australia": ("AUS", -44, -27, 135, 154),
}
PACIFIC = {
    "north": (17, 24, -161, -154),
    "western": (-7, 15, 140, 164),
    "central": (-5, 10, 164, 179.9),
    "south": (-16, -7, 149, -165),
    "eastern": (-3, 3, -93, -88),
}
REGIONS = tuple(AREAS)
NEW = REGIONS[2:]
SEED = 202612251
BORDER = SECOND / "source/countries"
EXCLUDE = [x for x in FILES if x != META] + [C / "sites.csv"]
FIRST = 2000
N = 40


def catalog():
    f = pd.read_csv(
        OUT / "sources/nglllh", sep=r"\s+", names=["station", "lat", "lon", "height"]
    )
    f["lon"] = (f.lon + 180) % 360 - 180
    g = pd.read_csv(
        OUT / "sources/holdings", sep=r"\s+", usecols=list(range(11))
    ).rename(columns={"Sta": "station"})
    f = f.merge(g[["station", "Dtbeg", "Dtend", "NumSol"]], validate="one_to_one")
    return f[f.station.str.fullmatch("[A-Z0-9]{4}") & (f.Dtend > "2025-12-01")].copy()


def past():
    tables = []
    for k in EXCLUDE:
        f = pd.read_csv(k).rename(
            columns={"Latitude": "lat", "Longitude": "lon", "station_phys": "station"}
        )
        tables.append(f[["station", "lat", "lon"]])
    return pd.concat(tables, ignore_index=True).dropna()


def sample(f, key, i, polygon):
    import shapely

    _, a, b, c, d = AREAS[key]
    h = (
        f[
            f.lat.between(a, b)
            & f.lon.between(c, d)
            & shapely.contains_xy(polygon, f.lon, f.lat)
            & (f.Dtbeg < "2017")
            & (f.NumSol >= 2136)
        ]
        .sort_values("station")
        .reset_index(drop=True)
    )
    pts = geo_km(h)
    seq = np.random.default_rng(SEED + i).permutation(len(h))
    early = seq[((h.Dtbeg < "2011") & (h.NumSol >= 0.6 * 365.25 * 15)).to_numpy()[seq]]
    chosen = []
    dist = np.full(len(h), np.inf)
    n = 64 if key in NEW else 0
    for _ in range(n):
        q = early[np.argmax(dist[early])]
        assert dist[q] >= 10.0
        chosen.append(q)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[q], axis=1))
    for q in seq:
        if len(chosen) == n + N:
            break
        if dist[q] < 10.0:
            continue
        chosen.append(q)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[q], axis=1))
    assert len(chosen) == n + N
    part = h.iloc[chosen].copy()
    part["role"] = ["reference"] * n + ["target"] * N
    part["region"] = key
    part["box"] = "-"
    return part.sort_values(["role", "station"])


def distant(f):
    s = f[(f.height <= 400.0) & (f.Dtbeg < "2010") & (f.NumSol >= 365.25 * 11)]
    coords = pd.DataFrame(geo_km(s), index=s.index)
    out = []
    kept = []
    for key, (a, b, c, d) in PACIFIC.items():
        lon = s.lon.between(c, d) if c < d else ((s.lon >= c) | (s.lon <= d))
        # Earlier, longer records take precedence within 100 km.
        h = (
            s[s.lat.between(a, b) & lon]
            .sort_values(["Dtbeg", "NumSol", "station"], ascending=[True, False, True])
            .copy()
        )
        pts = coords.loc[h.index].to_numpy()
        choice = []
        for j, p in enumerate(pts):
            if not kept or np.min(np.linalg.norm(np.array(kept) - p, axis=1)) >= 100.0:
                choice.append(j)
                kept.append(p)
        assert choice, key
        out.append(h.iloc[choice].assign(box=key, region="remote", role="reference"))
    return pd.concat(out, ignore_index=True).sort_values("station")


def durable(p, b):
    if p.exists():
        assert p.read_bytes() == b, p
    else:
        p.write_bytes(b)


def generate():
    import shapely

    assert sha(BORDER) == json.loads((X / "frame.json").read_bytes())["borders"]
    border = {
        s["properties"]["ADM0_A3"]: shapely.from_geojson(json.dumps(s["geometry"]))
        for s in json.loads(BORDER.read_bytes())["features"]
        if s["properties"]["ADM0_A3"] in {a[0] for a in AREAS.values()}
    }
    p = past()
    old = cKDTree(geo_km(p))
    f = catalog()
    previous = old.query(geo_km(f))[0]
    f = f[(~f.station.isin(p.station)) & (previous >= 5)].copy()
    h = [sample(f, k, i, border[v[0]]) for i, (k, v) in enumerate(AREAS.items())]
    s = pd.concat([*h, distant(f)], ignore_index=True)
    assert s.station.is_unique and set(s.station).isdisjoint(p.station)
    coords = geo_km(s)
    near = cKDTree(coords).query(coords, k=2)[0][:, 1]
    prior = old.query(coords)[0]
    assert near.min() >= 10.0 and prior.min() >= 5.0
    s["nearest_previous_km"] = prior
    s["catalogued_cas"] = s.station.isin(pd.read_csv(META).station)
    report = dict(
        seed=SEED,
        boxes=PACIFIC,
        sources={
            p.name + "_" + str(i): sha(p)
            for i, p in enumerate(
                [
                    *EXCLUDE,
                    OUT / "sources/holdings",
                    OUT / "sources/nglllh",
                    META,
                    BORDER,
                    HERE / "protocol.json",
                ]
            )
        },
        new_min_km=near.min(),
        prior_min_km=prior.min(),
        regions={},
        remote={
            k: sorted(v.station) for k, v in s[s.region == "remote"].groupby("box")
        },
    )
    for k in REGIONS:
        g = s[s.region == k]
        q = g[g.role == "target"]
        r = g[g.role == "reference"] if k in NEW else frame(k, "reference")
        d = cKDTree(geo_km(r)).query(geo_km(q))[0]
        assert len(q) == N and d.min() >= 5
        report["regions"][k] = dict(
            ref=len(r),
            targets=len(q),
            known_cas=int(q.catalogued_cas.sum()),
            nearest_km=np.percentile(d, [0, 50, 100]).tolist(),
        )
    durable(
        SITES, s.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    )
    report["sites"] = sha(SITES)
    if META_FILE.exists():
        assert json.loads(json.dumps(report)) == json.loads(META_FILE.read_bytes())
    else:
        dump(report, META_FILE)
    print(report["regions"], report["remote"])
    ROOT.mkdir(parents=True, exist_ok=True)


def sites(region=None, role=None):
    assert sha(SITES) == json.loads(META_FILE.read_bytes())["sites"]
    s = pd.read_csv(SITES, float_precision="round_trip", dtype={"station": str})
    if region:
        s = s[s.region == region]
    if role:
        s = s[s.role == role]
    return s.reset_index(drop=True)


def jobs(phase):
    assert phase in ("reference", "target")
    for v in sites(role=phase).itertuples():
        years = (
            range(max(FIRST, int(v.Dtbeg[:4])), 2026)
            if phase == "reference"
            else range(2017, 2027)
        )
        for y in years:
            yield f"{v.region}_{phase}", v.station, y


def origins(year):
    assert year in PERIOD
    return np.arange(timeidx(f"{year}-01-01"), timeidx(f"{year + 1}-01-01"))


if __name__ == "__main__":
    generate()
    print({k: len(list(jobs(k))) for k in ("reference", "target")})
