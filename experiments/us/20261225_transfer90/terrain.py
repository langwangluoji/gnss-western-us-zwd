"""Project static terrain features onto the transferable 25-km local grid."""

import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import Window
from scipy.ndimage import map_coordinates, uniform_filter
from transfer_setup import (
    BASE,
    HERE,
    REGIONS,
    SOURCES,
    dump,
    fixed,
    locations,
    projection,
    sha,
)

sys.path.insert(0, str(BASE.parent / "20261224_sonde19"))
import geometry19

URL = (
    "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/"
    "ETOPO_2022_v1_60s_N90W180_surface.tif"
)
PATH = SOURCES / URL.split("/")[-1]
COAST = geometry19.coast / "ne_50m_coastline.geojson"
STEP = 25_000.0
POS = ("sx", "sy", "sz", "slope_e", "slope_n", "rough500", "dheight", "coast500")


def relief():
    if PATH.is_file():
        return
    SOURCES.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=(30, 180)) as r:
        r.raise_for_status()
        with tmp.open("wb") as g:
            for data in r.iter_content(1048576):
                g.write(data)
        if "Content-Length" in r.headers:
            assert tmp.stat().st_size == int(r.headers["Content-Length"])
    with rasterio.open(tmp) as src:
        assert src.width == 21600 and src.height == 10800
    os.replace(tmp, PATH)


def projected_coast(region):
    """Use only segments with at least one endpoint within the geographic buffer."""
    features = json.loads(COAST.read_bytes())["features"]
    tra = Transformer.from_crs(4326, projection(region), always_xy=True)
    lon = {"japan": (110, 170), "east": (-115, -48)}[region]
    result = []
    for f in features:
        geom = f["geometry"]
        lines = (
            [geom["coordinates"]]
            if geom["type"] == "LineString"
            else geom["coordinates"]
        )
        for line in lines:
            a = np.asarray(line)
            hit = (
                (a[:, 0] >= lon[0])
                & (a[:, 0] <= lon[1])
                & (a[:, 1] >= 10)
                & (a[:, 1] <= 70)
            )
            ix = np.where(hit[:-1] | hit[1:])[0]
            if len(ix):
                for k in np.split(ix, np.where(np.diff(ix) > 1)[0] + 1):
                    xx, yy = tra.transform(*a[k[0] : k[-1] + 2].T)
                    result.append(np.column_stack([xx, yy]) / 1000.0)
    return result


def heights(region):
    # Preserve orientation, origin, grid step and neighbourhood of the western features.
    with np.load(geometry19.grid) as g:
        origin = g["origin"]
        n, m = g["height"].shape
    x, y = np.meshgrid(
        origin[0] + (np.arange(m) + 0.5) * STEP, origin[1] + (np.arange(n) + 0.5) * STEP
    )
    lon, lat = Transformer.from_crs(projection(region), 4326, always_xy=True).transform(
        x, y
    )
    with rasterio.open(PATH) as src:
        assert (src.width, src.height) == (21600, 10800) and src.crs.is_geographic
        assert np.isclose(src.res[0], 1 / 60) and np.isclose(src.res[1], 1 / 60)
        col, row = (~src.transform) * (lon, lat)
        c0, c1, r0, r1 = (
            int(col.min()) - 2,
            int(col.max()) + 3,
            int(row.min()) - 2,
            int(row.max()) + 3,
        )
        assert min(c0, r0) >= 0 and c1 < src.width and r1 < src.height
        h = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
        assert np.isfinite(h).all() and h.min() > -12000 and h.max() < 9000
        # Use zero for points at and below sea level in these two non-western domains.
        z = map_coordinates(
            np.maximum(h, 0), [row - r0 - 0.5, col - c0 - 0.5], order=1, mode="nearest"
        )
        info = dict(
            crs=src.crs.to_string(),
            grid_points=z.size,
            minimum=float(z.min()),
            maximum=float(z.max()),
            projected=projection(region),
        )
    return origin, z, info


def get_static(region, df):
    if region == "west":
        return geometry19.geometry(df), dict(
            projected=projection(region), geometry=sha(geometry19.grid)
        )
    pos = locations(df, region)
    origin, z, info = heights(region)
    ix, iy = np.rint((pos * 1000 - origin) / STEP - 0.5).astype(int).T
    assert (
        min(ix.min(), iy.min()) >= 2
        and ix.max() < z.shape[1] - 2
        and iy.max() < z.shape[0] - 2
    )
    gy, gx = np.gradient(z, STEP)
    rough = np.sqrt(np.maximum(uniform_filter(z * z, 5) - uniform_filter(z, 5) ** 2, 0))
    h = df.height.values
    coast = geometry19.distance_to_coast(pos, projected_coast(region))
    return np.c_[
        pos / 1000.0,
        h / 3000.0,
        gx[iy, ix] / 0.1,
        gy[iy, ix] / 0.1,
        rough[iy, ix] / 500.0,
        (h - z[iy, ix]) / 1000.0,
        coast / 500.0,
    ].astype("f4"), info


def generate():
    relief()
    info = dict(
        source=URL,
        dem=sha(PATH),
        coast=sha(COAST),
        notes="West keeps its existing 25 km grid. The two other domains sample a 60-arcsecond ETOPO 2022 terrain surface at 25 km centers by bilinear interpolation, clipping heights below sea level to zero before interpolation. Height differences with ellipsoidal GNSS heights are features, not geoid-corrected offsets. Roughness is the 5 by 5 grid standard deviation. Coast is projected distance to Natural Earth 1:50m segments.",
    )
    summaries = []
    for region in REGIONS:
        f = fixed(region)
        d, info[region] = get_static(region, f)
        assert d.shape == (len(f), 8) and np.isfinite(d).all()
        np.testing.assert_allclose(
            f[["x", "y"]].to_numpy() / 1e6, d[:, :2], atol=2.0e-7
        )
        f[list(POS)] = d
        f["coast_km"] = d[:, 7].astype(float) * 500
        summaries.append(f)
        print(
            region,
            len(f),
            "relief",
            (500 * f.rough500).describe().round(2).to_dict(),
            "coast",
            np.round(np.percentile(f.coast_km, [0, 50, 100]), 2),
        )
    static = pd.concat(summaries, ignore_index=True)
    assert static.station.tolist() == fixed().station.tolist()
    path = HERE / "geometry.csv"
    raw = static.to_csv(index=False, lineterminator="\n", float_format="%.12g")
    if path.exists() and raw != path.read_text():
        raise ValueError("Changed static geography")
    if not path.exists():
        path.write_bytes(raw.encode())
    info["frame"] = sha(HERE / "sites.csv")
    info["output"] = sha(path)
    dump(info, HERE / "geography.json")


if __name__ == "__main__":
    generate()
