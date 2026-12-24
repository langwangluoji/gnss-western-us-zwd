"""Build only the site coordinates and issue calendar, never pass sonde values to a model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.ndimage import map_coordinates, uniform_filter

sys.path.insert(0, "research/engine/tools/terrain_diffusion")
from coast_features import CRS, distance_to_coast, load_coast

from fetch import ids, root

data = root.parent / "data_v1"
grid = Path(
    "artifacts/legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1/02_data/processed/gnss_field_server_v1/geometry.npz"
)
coast = Path("research/engine/results/20261125_temporal_continuous_data/coast_source")
geoid = root.parent / "dem_v1/us_nga_egm96_15.tif"


def geometry(df):
    x, y = Transformer.from_crs(4326, CRS, always_xy=True).transform(
        df.lon.values, df.lat.values
    )
    xy = np.c_[x, y]
    with np.load(grid) as g:
        z = g["height"]
        uv = (xy - g["origin"]) / 25000 - 0.5
    gy, gx = np.gradient(z, 25000.0)
    rough = np.sqrt(np.maximum(uniform_filter(z * z, 5) - uniform_filter(z, 5) ** 2, 0))
    ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, z.shape[1] - 1)
    iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, z.shape[0] - 1)
    h = df.height.to_numpy()
    lines, _ = load_coast(coast)
    return np.c_[
        xy / 1e6,
        h / 3000,
        gx[iy, ix] / 0.1,
        gy[iy, ix] / 0.1,
        rough[iy, ix] / 500,
        (h - z[iy, ix]) / 1000,
        distance_to_coast(xy / 1000, lines) / 500,
    ].astype("f4")


def main():
    root.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(data / "split.csv")
    tr = frame[frame.role == "train"].iloc[::17]
    np.testing.assert_allclose(
        geometry(tr), np.load(data / "geometry.npz")["train"][::17], atol=2e-6
    )
    rows, ts = [], []
    for p in sorted(Path("data/data/2019").glob("*_met")):
        with p.open() as f:
            next(f)
            row = next(f, "").split(",")
        if len(row) < 6 or not (
            25 <= float(row[3]) <= 50 and -125 <= float(row[4]) <= -110
        ):
            continue
        a = pd.read_csv(p, usecols=[0, 3, 4, 5]).drop_duplicates("Unnamed: 0")
        assert a[["LAT", "LON", "ELV"]].nunique().max() == 1
        rows.append([p.name[:11], *a.iloc[0, 1:].values])
        ts.extend(a.iloc[:, 0].values)
    df = pd.DataFrame(rows, columns=["site", "lat", "lon", "H"])
    assert list(df.site.str[-5:]) == ids
    with rasterio.open(geoid) as f:
        assert f.crs.is_geographic
        col, row = (~f.transform) * (df.lon.to_numpy(), df.lat.to_numpy())
        df["N"] = map_coordinates(
            f.read(1), [row - 0.5, col - 0.5], order=1, mode="constant", cval=np.nan
        )
    assert df.N.between(-70, 0).all()
    df["height"] = df.H + df.N
    q = geometry(df)
    df["coast_km"] = q[:, 7] * 500
    df["relief_m"] = q[:, 5] * 500
    df.to_csv(root / "sites.csv", index=False)
    ticks = np.unique(np.array(ts, dtype="datetime64[h]").astype("i8"))
    assert ticks.min() >= 429528 and ticks.max() < 438288
    times = np.unique(ticks[:, None] - np.arange(7))
    np.savez(root / "query.npz", q=q, times=times, ticks=ticks)
    print(df.to_string(index=False), len(ticks), len(times))


if __name__ == "__main__":
    main()
