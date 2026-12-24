"""Terrain features for the four regional frames. Longitude wraps in New Zealand."""

import json
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.ndimage import uniform_filter
from pacific_frame import AREAS, REGIONS, NEW, X, HERE, SITES, sites, durable, dump, sha
from terrain import POS, STEP, COAST, PATH, URL, get_static, geometry19


def southern(region, df):
    _, a, b, c, d = AREAS[region]
    assert region in NEW
    projection = f"+proj=lcc +lat_0={(a + b) / 2} +lon_0={(c + d) / 2} +lat_1={a + 1} +lat_2={b - 1} +datum=WGS84 +units=m"
    forward = Transformer.from_crs(4326, projection, always_xy=True)
    xy = np.array(forward.transform(df.lon.to_numpy(), df.lat.to_numpy())).T
    start = (np.floor(xy.min(0) / STEP) - 5) * STEP
    end = (np.ceil(xy.max(0) / STEP) + 5) * STEP
    xx, yy = np.meshgrid(
        *(np.arange(i, j, STEP) + STEP / 2 for i, j in zip(start, end))
    )
    lon, lat = Transformer.from_crs(projection, 4326, always_xy=True).transform(xx, yy)
    with rasterio.open(PATH) as src:
        assert (src.width, src.height) == (21600, 10800) and src.crs.is_geographic
        col, row = (~src.transform) * (lon, lat)
        rc = np.c_[row.ravel(), col.ravel()] - 0.5
        indices = np.floor(rc)
        weight = rc - indices
        z = np.zeros(len(rc))
        for j in range(2):
            for i in range(2):
                y, x = (indices + np.array([j, i]) + 0.5).T
                assert y.min() >= 0 and y.max() < src.height
                east, north = src.transform * (x % src.width, y)
                v = np.array(list(src.sample(zip(east, north))))[:, 0].astype(float)
                assert np.isfinite(v).all() and v.min() > -12000 and v.max() < 9000
                z += np.maximum(v, 0) * np.prod(1 - np.abs(weight - [j, i]), axis=1)
        z = z.reshape(xx.shape)
    parts = []
    clip = shapely.union_all(
        [shapely.box(105, -67, 180, -10), shapely.box(-180, -67, -157, -10)]
    )
    for feature in json.loads(COAST.read_bytes())["features"]:
        line = shapely.from_geojson(json.dumps(feature["geometry"]))
        for seg in shapely.get_parts(shapely.intersection(line, clip)):
            if isinstance(seg, shapely.LineString) and not seg.is_empty:
                parts.append(
                    np.column_stack(forward.transform(*np.asarray(seg.coords).T)) / 1000
                )
    coast = geometry19.distance_to_coast(xy / 1000.0, parts)
    coast2 = shapely.distance(
        shapely.points(xy / 1000.0),
        shapely.multilinestrings([shapely.LineString(p) for p in parts]),
    )
    np.testing.assert_allclose(coast, coast2, atol=0.0001)
    iy, ix = np.rint((xy - start) / STEP - 0.5).astype(int).T[::-1]
    assert (
        iy.min() >= 2
        and ix.min() >= 2
        and iy.max() + 2 < len(z)
        and ix.max() + 2 < z.shape[1]
    )
    gy, gx = np.gradient(z, STEP)
    u = np.sqrt(np.maximum(uniform_filter(z * z, 5) - uniform_filter(z, 5) ** 2, 0))
    h = df.height.to_numpy()
    feat = np.c_[
        xy / 1.0e6,
        h / 3000,
        gx[iy, ix] / 0.1,
        gy[iy, ix] / 0.1,
        u[iy, ix] / 500.0,
        (h - z[iy, ix]) / 1000.0,
        coast / 500.0,
    ]
    return feat.astype("f4"), dict(
        projected=projection, grid=z.shape, minimum=z.min(), maximum=z.max()
    )


def generate():
    inputs = json.loads((X / "geography.json").read_bytes())
    assert sha(PATH) == inputs["dem"] and sha(COAST) == inputs["coast"]
    stats = dict(
        dem=inputs["dem"],
        url=URL,
        coast=inputs["coast"],
        sites=sha(SITES),
        description="Prior regional projection and height features in western USA and Japan. Southern domains use 25 km grids on ETOPO 2022, equal projection convention. Bilinear height with negative cells truncated to zero, 5 by 5 relief, projected coastline distance and ellipsoidal GNSS height as descriptive input.",
    )
    frames = []
    for k in REGIONS:
        f = sites(k)
        a, info = southern(k, f) if k in NEW else get_static(k, f)
        assert np.isfinite(a).all() and min(a[:, 7]) >= 0 and np.max(a[:, 7]) < 5
        f["x"], f["y"] = a[:, :2].astype(float).T * 1e6
        f[list(POS)] = a
        f["coast_km"] = a[:, 7].astype(float) * 500.0
        frames.append(f)
        stats[k] = dict(
            **info,
            coast_km=np.percentile(f.coast_km, [0, 50, 100]).tolist(),
            roughness_m=np.percentile(f.rough500 * 500, [0, 50, 100]).tolist(),
        )
        print(k, len(f), stats[k]["coast_km"], stats[k]["roughness_m"])
    p = HERE / "static.csv"
    df = pd.concat(frames, ignore_index=True)
    assert df.station.tolist() == sites().query("region!='remote'").station.tolist()
    durable(
        p, df.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    )
    stats["output"] = sha(p)
    meta = HERE / "terrain.json"
    if meta.exists():
        assert json.loads(json.dumps(stats)) == json.loads(meta.read_bytes())
    else:
        dump(stats, meta)


if __name__ == "__main__":
    generate()
