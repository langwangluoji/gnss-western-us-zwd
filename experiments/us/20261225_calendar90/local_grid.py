"""Earth relief, coast proximity and site geometry without observations."""

import json

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from scipy.ndimage import map_coordinates, uniform_filter

from archive_design import (
    AREAS,
    DOMAINS,
    HERE,
    STATIONS,
    X,
    dump,
    projection,
    sha,
    sites,
)
from terrain import COAST, PATH, POS, STEP, URL, geometry19

STATIC = HERE / "static.csv"
SOURCE = HERE / "surface.json"


def local_coast(key, xy):
    """Clip the global lines before projecting. Keep all coastlines inside a large buffer."""
    a, b, w, e, _ = AREAS[key]
    clip = shapely.box(w - 40, a - 20, e + 40, min(b + 20, 88))
    forward = Transformer.from_crs(4326, projection(key), always_xy=True)
    segs = []
    for f in json.loads(COAST.read_bytes())["features"]:
        g = shapely.intersection(shapely.from_geojson(json.dumps(f["geometry"])), clip)
        for sub in shapely.get_parts(g):
            if isinstance(sub, shapely.LineString) and not sub.is_empty:
                segs.append(
                    np.column_stack(forward.transform(*np.asarray(sub.coords).T))
                    / 1000.0
                )
    dist = geometry19.distance_to_coast(xy / 1000, segs)
    direct = shapely.distance(
        shapely.points(xy / 1000),
        shapely.multilinestrings(
            shapely.linestrings(
                np.vstack(segs),
                indices=np.repeat(np.arange(len(segs)), list(map(len, segs))),
            )
        ),
    )
    np.testing.assert_allclose(direct, dist, atol=1.0e-4, rtol=1.0e-6)
    return dist


def terrain_field(key, xy):
    origin = (np.floor(xy.min(0) / STEP) - 5) * STEP
    stop = (np.ceil(xy.max(0) / STEP) + 5) * STEP
    x, y = np.meshgrid(
        *(np.arange(u, v, STEP) + STEP / 2 for u, v in zip(origin, stop))
    )
    lon, lat = Transformer.from_crs(projection(key), 4326, always_xy=True).transform(
        x, y
    )
    with rasterio.open(PATH) as src:
        assert (src.width, src.height) == (21600, 10800) and src.crs.is_geographic
        col, row = (~src.transform) * (lon, lat)
        c = int(col.min()) - 2
        r = int(row.min()) - 2
        h = src.read(
            1, window=Window(c, r, int(col.max()) + 3 - c, int(row.max()) + 3 - r)
        ).astype(float)
        assert np.isfinite(h).all() and h.min() > -12000 and h.max() < 9000
        assert (
            min(c, r) >= 0 and col.max() + 3 < src.width and row.max() + 3 < src.height
        )
        z = map_coordinates(
            np.maximum(h, 0), [row - r - 0.5, col - c - 0.5], order=1, mode="nearest"
        )
    ix, iy = np.rint((xy - origin) / STEP - 0.5).astype(int).T
    assert (
        min(ix.min(), iy.min()) >= 2
        and ix.max() < z.shape[1] - 2
        and iy.max() < z.shape[0] - 2
    )
    gy, gx = np.gradient(z, STEP)
    u = np.sqrt(np.maximum(uniform_filter(z * z, 5) - uniform_filter(z, 5) ** 2, 0.0))
    info = dict(origin=origin.tolist(), shape=list(z.shape), crs=projection(key))
    return z[iy, ix], gx[iy, ix], gy[iy, ix], u[iy, ix], info


def geometry(key):
    f = sites(key)
    xy = f[["x", "y"]].values
    z, gx, gy, u, info = terrain_field(key, xy)
    h = f.height.to_numpy()
    c = local_coast(key, xy)
    features = np.c_[
        xy / 1.0e6, h / 3000, gx / 0.1, gy / 0.1, u / 500.0, (h - z) / 1000.0, c / 500.0
    ].astype("f4")
    assert np.isfinite(features).all() and np.all(c >= 0) and c.max() < 2500.0
    f[list(POS)] = features
    f["coast_km"] = features[:, 7].astype(float) * 500.0
    info.update(
        coast_km=np.percentile(c, [0, 50, 100]).tolist(),
        rough_m=np.percentile(u, [0, 50, 100]).tolist(),
    )
    return f, info


def make():
    checks = json.loads((X / "geography.json").read_bytes())
    assert sha(PATH) == checks["dem"] and sha(COAST) == checks["coast"]
    info = dict(
        dem=checks["dem"],
        coast=checks["coast"],
        source=URL,
        sites=sha(STATIONS),
        step_m=STEP,
        definition="60 arcsecond ETOPO 2022 relief; negative cells set to zero before bilinear sampling. 25 km projected grid slopes, 5 x 5 cell relief and GNSS height minus relief as a feature, without geoid correction. Projected distances to Natural Earth 1:50m coastlines. A second segment-distance implementation checks every site.",
    )
    tables = []
    for key in DOMAINS:
        f, info[key] = geometry(key)
        tables.append(f)
        print(key, info[key], flush=True)
    frame = pd.concat(tables, ignore_index=True)
    assert frame.station.tolist() == sites().station.tolist()
    data = frame.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    if STATIC.is_file():
        assert STATIC.read_bytes() == data
    else:
        STATIC.write_bytes(data)
    info["output"] = sha(STATIC)
    if SOURCE.is_file():
        assert json.loads(SOURCE.read_bytes()) == info
    else:
        dump(info, SOURCE)


if __name__ == "__main__":
    make()
