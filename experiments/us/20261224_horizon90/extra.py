"""Construct additional query locations without accessing validation observables."""

import argparse
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
import requests
from daily import DATA, GF, HERE, LAYOUTS, META, OUT, dump, sha, stations
from pyproj import Transformer
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist

sys.path.insert(0, str(HERE.parent / "20261224_sonde19"))
from geometry19 import CRS, geoid, geometry

EXTRA = OUT / "extra"
SOURCES = OUT / "sources"
SONDE = GF / "sonde19"
BASE = "https://www.ncei.noaa.gov/pub/data/igra/"
PROVIDERS = {
    "holdings": "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt",
    "nglllh": "https://geodesy.unr.edu/gps_timeseries/IGS20/llh/llh.out",
    "igralist": BASE + "igra2-station-list.txt",
}
FIRST = "20261210_0.2"


def meta():
    for dest, url in PROVIDERS.items():
        p = SOURCES / dest
        if not p.exists():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)


def project(f):
    c = Transformer.from_crs(4326, CRS, always_xy=True)
    x, y = c.transform(f.lon.to_numpy(), f.lat.to_numpy())
    return np.column_stack([x, y]) / 1e3


def attributes(df):
    a = geometry(df)
    for i, k in enumerate(
        ["sx", "sy", "sz", "slope_e", "slope_n", "rough500", "dheight", "coast500"]
    ):
        df[k] = a[:, i]
    df["x"] = a[:, 0] * 1e6
    df["y"] = a[:, 1] * 1e6
    df["coast_km"] = a[:, 7] * 500
    return df


def spatial():
    i = pd.read_csv(SOURCES / "holdings", sep=r"\s+", usecols=list(range(11)))
    i = i.rename(
        columns={
            "Sta": "station",
            "Lat(deg)": "lat",
            "Long(deg)": "lon",
            "Hgt(m)": "height",
        }
    )
    i["lon"] = (i.lon + 180) % 360 - 180
    codes = set(pd.read_csv(META).station) | set(
        pd.read_csv(DATA / "split.csv").station
    )
    f = i[
        (i.lat.between(32, 49))
        & i.lon.between(-125, -110)
        & (i.Dtend > "2025-12-01")
        & (i.Dtbeg < "2022-01-01")
        & ~i.station.isin(codes)
        & (i.NumSol >= 1300)
        & i.station.str.fullmatch("[A-Z0-9]{4}")
    ].copy()
    exact = pd.read_csv(
        SOURCES / "nglllh", sep=r"\s+", names=["station", "lat", "lon", "height"]
    )
    exact["lon"] = (exact.lon + 180) % 360 - 180
    f = f[["station", "Dtbeg", "Dtend", "NumSol"]].merge(
        exact, on="station", validate="one_to_one"
    )
    all_sites = pd.read_csv(DATA / "split.csv")
    ref = stations("train").iloc[LAYOUTS[FIRST]]
    f["nearest_old_km"] = cdist(project(f), project(all_sites)).min(axis=1)
    f["nearest_ref_km"] = cdist(project(f), project(ref)).min(axis=1)
    f = (
        f[f.nearest_old_km > 5]
        .copy()
        .sort_values(["nearest_ref_km", "station"])
        .reset_index(drop=True)
    )
    f["quartile"] = pd.qcut(f.nearest_ref_km, 4, labels=False)
    rng = np.random.default_rng(20261224)
    coords = project(f)
    take = []
    for k in range(4):
        n = 0
        for j in rng.permutation(np.flatnonzero(f.quartile.values == k)):
            if not take or np.linalg.norm(coords[take] - coords[j], axis=1).min() >= 10:
                take.append(int(j))
                n += 1
            if n == 25:
                break
    f["chosen"] = f.index.isin(take)
    f.to_csv(EXTRA / "eligible.csv", index=False)
    print("eligible", len(f), "chosen", len(take))
    ans = attributes(f[f.chosen].sort_values("station").reset_index(drop=True))
    return ans


def sonde():
    orig = pd.read_csv(SONDE / "sites.csv").rename(columns={"site": "station"})
    orig["sample"] = "local"
    new = []
    for a in (SOURCES / "igralist").read_text(encoding="utf-8").splitlines():
        if a[:2] != "US":
            continue
        lat, lon, h = map(float, [a[12:20], a[21:30], a[31:37]])
        if (
            25 <= lat <= 50
            and -125 <= lon <= -110
            and h > -500
            and int(a[72:76]) <= 2021
            and int(a[77:81]) >= 2025
            and a[:11] not in set(orig.station)
        ):
            new.append([a[:11], lat, lon, h, "addition"])
    df = pd.DataFrame(new, columns=["station", "lat", "lon", "H", "sample"])
    with rasterio.open(geoid) as f:
        col, row = (~f.transform) * (df.lon.to_numpy(), df.lat.to_numpy())
        df["N"] = map_coordinates(
            f.read(1), [row - 0.5, col - 0.5], order=1, mode="constant", cval=np.nan
        )
    assert df.N.between(-70, 0).all()
    df["height"] = df.H + df.N
    p = attributes(
        pd.concat([orig.drop(columns=["coast_km", "relief_m"]), df], ignore_index=True)
    )
    p["nearest_ref_km"] = cdist(
        project(p), project(stations("train").iloc[LAYOUTS[FIRST]])
    ).min(1)
    print("IGRA locations", len(p), p.station.tolist())
    return p


def candidate_locations():
    EXTRA.mkdir(exist_ok=True, parents=True)
    SOURCES.mkdir(exist_ok=True, parents=True)
    meta()
    for name, func in [("spatial", spatial), ("sonde", sonde)]:
        f = func()
        assert f.station.is_unique and not f.isna().any().any()
        for base in [HERE, EXTRA]:
            path = base / (name + "_sites.csv")
            if path.exists():
                prior = pd.read_csv(path)
                if prior.station.tolist() != f.station.tolist():
                    raise ValueError(
                        "Candidate pool changed in updated public index. Use frozen table."
                    )
            else:
                f.to_csv(path, index=False, float_format="%.10g")
    print("query lists fixed")


def sonde_path(st):
    file = st + "-data.txt.zip"
    path = SONDE / "noaa" / file
    if path.exists():
        return path
    return EXTRA / "noaa" / file


def fetch_profile(st):
    p = sonde_path(st)
    p.parent.mkdir(exist_ok=True, parents=True)
    url = BASE + "data/data-por/" + p.name
    if not p.exists():
        tmp = p.with_suffix(".download")
        for t in range(3):
            try:
                with requests.get(url, stream=True, timeout=(25, 120)) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as g:
                        for part in r.iter_content(1048576):
                            g.write(part)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError("not a ZIP")
                os.replace(tmp, p)
                break
            except Exception as e:
                if t == 2:
                    raise
                print(type(e).__name__, st, flush=True)
    assert zipfile.is_zipfile(p)
    print(st, p.stat().st_size, flush=True)
    return dict(site=st, sha256=sha(p), size=p.stat().st_size, url=url)


def download_profiles():
    ids = pd.read_csv(HERE / "sonde_sites.csv").station.tolist()
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(fetch_profile, ids))
    dump(rows, EXTRA / "igra_input.json")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--profiles", action="store_true")
    a = args.parse_args()
    if a.profiles:
        download_profiles()
    else:
        candidate_locations()
