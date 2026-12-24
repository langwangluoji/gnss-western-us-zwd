"""Metadata, geometries and archive hashes only. No sounding profiles read here."""

import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
from terrain import POS, geometry19, get_static
from transfer_setup import HERE, OUT, ROOT, fixed, locations, sha

DIR = ROOT / "igra"
URL = "https://www.ncei.noaa.gov/pub/data/igra/data/data-por/"
LOCAL = Path("data/data")


def metadata():
    frames = []
    for region, country, box in [
        ("east", "US", (34, 45, -88, -72)),
        ("japan", "JA", (31, 45, 130, 146)),
    ]:
        records = []
        for a in (OUT / "sources" / "igralist").read_text(encoding="utf8").splitlines():
            if a[:2] != country:
                continue
            lat, lon, alt = map(float, [a[12:20], a[21:30], a[31:37]])
            if alt <= -500 or int(a[72:76]) > 2017 or int(a[77:81]) < 2025:
                continue
            if not (box[0] <= lat <= box[1] and box[2] <= lon <= box[3]):
                continue
            records.append(dict(station=a[:11], region=region, lat=lat, lon=lon, H=alt))
        f = pd.DataFrame(records)
        with rasterio.open(geometry19.geoid) as d:
            x, y = (~d.transform) * (f.lon.to_numpy(), f.lat.to_numpy())
            f["N"] = map_coordinates(
                d.read(1), [y - 0.5, x - 0.5], order=1, mode="constant", cval=np.nan
            )
        f["height"] = f.H + f.N
        a, _ = get_static(region, f)
        f[list(POS)] = a
        f["x"], f["y"] = (locations(f, region) * 1000).T
        f["coast_km"] = f.coast500 * 500
        ref = fixed(region, "reference")
        dist = cdist(locations(f, region), locations(ref, region))
        f["nearest_km"] = dist.min(1)
        f["retained_km"] = dist[:, dist.min(0) >= 2.0].min(1)
        f["network_removals"] = (dist.min(0) < 2).sum()
        frames.append(f)
    result = pd.concat(frames, ignore_index=True)
    assert (
        result.station.is_unique
        and np.isfinite(result.select_dtypes("number")).all().all()
    )
    assert (result.retained_km >= 2).all()
    return result


def profile_path(st):
    return DIR / f"{st}-data.txt.zip"


def get(st):
    p = profile_path(st)
    url = URL + p.name
    if not p.exists():
        tmp = p.with_suffix(".part")
        for k in range(3):
            try:
                with requests.get(url, stream=True, timeout=(16, 150)) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as g:
                        for buf in r.iter_content(1024**2):
                            g.write(buf)
                    if not zipfile.is_zipfile(tmp):
                        raise ValueError("Expected zip from NCEI")
                    os.replace(tmp, p)
                    break
            except Exception:
                if k >= 2:
                    raise
                time.sleep(10 + 8 * k)
    assert zipfile.is_zipfile(p)
    print(st, p.stat().st_size, flush=True)
    return dict(station=st, url=url, bytes=p.stat().st_size, sha256=sha(p))


def local(st, year):
    return LOCAL / str(year) / (st + "_met")


def save(frame, name):
    path = HERE / (name + ".csv")
    raw = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if path.exists():
        if raw != path.read_text():
            raise ValueError("Source snapshot differs from original")
    else:
        path.write_bytes(raw.encode())


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    f = metadata()
    save(f, "sonde_geometry")
    print(f.groupby("region").retained_km.describe().to_string(), flush=True)
    records = []
    for st in f.station:
        for yr in range(2014, 2020):
            p = local(st, yr)
            if p.exists():
                records.append(
                    dict(station=st, year=yr, bytes=p.stat().st_size, sha256=sha(p))
                )
    save(pd.DataFrame(records), "provided_profiles")
    with ThreadPoolExecutor(2) as pool:
        save(pd.DataFrame(list(pool.map(get, f.station))), "igra_sources")


if __name__ == "__main__":
    main()
