"""Local-only terrain extraction for stratification; inputs use the older 25 km grid."""

import numpy as np
import pandas as pd
import rasterio
from daily import GF, HERE, OUT, dump, sha, stations
from rasterio.windows import Window

DEM = GF / "dem_v1"
GRID = DEM / "west_srtm_3s.tif"
LARGE = (
    GF.parent
    / "legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1/02_data/processed"
)
SOURCE = LARGE / "field_generation_v1/terrain.json"
GEO = LARGE / "gnss_field_server_v1/geometry.npz"


def sample(src, lon, lat):
    col, row = (~src.transform) * (lon, lat)
    phi = np.deg2rad(lat)
    dx = 111320 * np.cos(phi) / (1200 * np.sqrt(1 - 0.00669438 * np.sin(phi) ** 2))
    dy = 110574 / (1200 * (1 - 0.00669438 * np.sin(phi) ** 2) ** 1.5)
    wx, wy = int(5000 / dx) + 2, int(5000 / dy) + 2
    c, r = int(col) - wx, int(row) - wy
    win = Window(c, r, wx * 2 + 1, wy * 2 + 1)
    a = src.read(1, window=win, boundless=True, fill_value=-32768)
    x = (np.arange(a.shape[1]) + c + 0.5 - col) * dx
    y = (row - np.arange(a.shape[0]) - r - 0.5) * dy
    xx, yy = np.meshgrid(x, y)
    circle = xx**2 + yy**2 <= 5000**2
    use = circle & (a != -32768)
    frac = use.sum() / circle.sum()
    if use.sum() < 10:
        return frac, np.nan, np.nan, np.nan
    z = a[use].astype(float)
    design = np.column_stack([xx[use], yy[use], np.ones_like(z)])
    b = np.linalg.lstsq(design, z, rcond=None)[0]
    return frac, z.std(), b[0], b[1]


def main():
    import json

    terrain = json.loads(SOURCE.read_bytes())
    assert terrain["geometry_sha256"] == sha(GEO)
    with rasterio.open(GRID) as src:
        assert src.crs.to_epsg() == 4326 and src.nodata == -32768
        assert np.isclose(src.res[0], 1 / 1200)
        original = pd.read_csv(DEM / "station_terrain.csv").set_index("station")
        checked = stations("dev").iloc[::10]
        for p in checked.itertuples():
            a = sample(src, p.lon, p.lat)
            b = original.loc[
                p.station, ["fraction_5", "relief_5", "east_5", "north_5"]
            ].to_numpy(float)
            np.testing.assert_allclose(a, b, atol=1.0e-8, equal_nan=True)
        rows = []
        for frame in (
            stations("test"),
            pd.read_csv(HERE / "spatial_sites.csv"),
            pd.read_csv(HERE / "sonde_sites.csv"),
        ):
            for p in frame.itertuples():
                frac, rough, x, y = sample(src, p.lon, p.lat)
                rows.append(
                    dict(
                        station=p.station,
                        fraction=frac,
                        relief=rough,
                        slope=np.hypot(x, y),
                    )
                )
    d = pd.DataFrame(rows)
    path = OUT / "srtm_strata.csv"
    assert len(d) == 341 and d.station.is_unique
    d.to_csv(path, index=False)
    info = dict(
        sha256=sha(path),
        dem=sha(GRID),
        geoid=sha(DEM / "us_nga_egm96_15.tif"),
        model_grid=sha(GEO),
        grid_source=sha(SOURCE),
        coast=sha(
            "research/engine/results/20261125_temporal_continuous_data/coast_source/ne_50m_coastline.geojson"
        ),
        algorithm="5 km circular window, standard deviation in m and gradient of fitted plane, valid area at least 50%. Static diagnostics only.",
        checked_development_sites=len(checked),
        sites=len(d),
        incomplete=int((d.fraction < 0.5).sum()),
    )
    dump(info, HERE / "terrain_check.json")
    print(info, flush=True)


if __name__ == "__main__":
    main()
