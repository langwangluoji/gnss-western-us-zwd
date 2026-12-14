"""CGIAR-CSI SRTM v4.1 tiles, isolated from observation arrays."""

from pathlib import Path
import concurrent.futures as cf
import hashlib, json, sys, time, zipfile
import requests, numpy as np, pandas as pd, rasterio as rio

root = Path("artifacts/ground_field_v2/dem_v1")
raw = root / "srtm"
raw.mkdir(parents=True, exist_ok=True)
out = Path("experiments/us/20261214_dem")
out.mkdir(parents=True, exist_ok=True)
base = "https://srtm.csi.cgiar.org/wp-content/uploads/files/srtm_5x5/TIFF/"
tiles = [
    f"srtm_{i:02}_{j:02}"
    for j in range(3, 8)
    for i in range(12, 15)
    if (i, j) != (12, 7)
]


def download(name):
    path = raw / (name + ".zip")
    for retry in range(3):
        try:
            if not path.exists():
                tmp = path.with_suffix(".part")
                with (
                    requests.get(base + path.name, timeout=(15, 90), stream=True) as r,
                    tmp.open("wb") as f,
                ):
                    r.raise_for_status()
                    for chunk in r.iter_content(2**18):
                        f.write(chunk)
                with zipfile.ZipFile(tmp) as z:
                    assert not z.testzip()
                tmp.replace(path)
            with zipfile.ZipFile(path) as z:
                key = next(k for k in z.namelist() if k.lower().endswith(".tif"))
                image = raw / (name + ".tif")
                if not image.exists():
                    tmp = image.with_suffix(".tmp")
                    tmp.write_bytes(z.read(key))
                    tmp.replace(image)
            with rio.open(image) as ds:
                print(name, ds.shape, ds.bounds, ds.nodata, flush=True)
            return
        except Exception as e:
            print(name, str(e)[:120], flush=True)
            time.sleep(2 + retry)


def geoid():
    path = root / "us_nga_egm96_15.tif"
    if not path.exists():
        r = requests.get("https://cdn.proj.org/us_nga_egm96_15.tif", timeout=60)
        r.raise_for_status()
        assert (
            hashlib.sha256(r.content).hexdigest()
            == "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d"
        )
        path.write_bytes(r.content)
    assert (
        digest(path)
        == "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d"
    )


if __name__ == "__main__" and "fetch" in sys.argv:
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(download, tiles))


mosaic = root / "west_srtm_3s.tif"
nod = -32768


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    from rasterio.windows import Window
    from rasterio.transform import from_origin

    rows = []
    tmp = mosaic.with_suffix(".building.tif")
    with rio.open(
        tmp,
        "w",
        width=18000,
        height=30000,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=from_origin(-125, 50, 1 / 1200, 1 / 1200),
        nodata=nod,
        tiled=True,
        blockxsize=400,
        blockysize=400,
        compress="deflate",
        predictor=2,
        num_threads=3,
    ) as dst:
        dst.update_tags(
            source="CGIAR-CSI / CIAT SRTM 4.1",
            vertical="EGM96 metres",
            missing="srtm_12_07",
        )
        for name in tiles + ["srtm_12_07"]:
            _, i, j = name.split("_")
            x, y = (int(i) - 12) * 6000, (int(j) - 3) * 6000
            win = Window(x, y, 6000, 6000)
            if name in tiles:
                with rio.open(raw / (name + ".tif")) as src:
                    assert (
                        src.shape == (6000, 6000)
                        and src.crs.to_epsg() == 4326
                        and src.nodata == nod
                    )
                    np.testing.assert_allclose(
                        src.bounds, dst.window_bounds(win), atol=1e-7, rtol=0
                    )
                    a = src.read(1)
                    assert a.dtype == np.int16
                    rows.append(
                        dict(
                            tile=name,
                            url=base + name + ".zip",
                            sha256=digest(raw / (name + ".zip")),
                            valid=int((a != nod).sum()),
                        )
                    )
            else:
                a = np.full((6000, 6000), nod, dtype="int16")
            dst.write(a, 1, window=win)
    with rio.open(tmp) as dst:
        for name in tiles:
            with rio.open(raw / (name + ".tif")) as src:
                assert np.array_equal(
                    src.read(1), dst.read(1, window=dst.window(*src.bounds))
                )
    tmp.replace(mosaic)
    pd.DataFrame(rows).to_csv(out / "tiles.csv", index=False)
    with zipfile.ZipFile(raw / "srtm_13_03.zip") as z:
        (root / "CIAT_README.txt").write_bytes(z.read("readme.txt"))
    print("verified", len(rows), sum(r["valid"] for r in rows))


if __name__ == "__main__" and "build" in sys.argv:
    build()


def features():
    geoid()
    from scipy.ndimage import map_coordinates
    from rasterio.windows import Window

    split = pd.read_csv(root.parent / "data_v1/split.csv")
    stations = split[split.role.isin(["train", "dev"])].copy()
    with rio.open(root / "us_nga_egm96_15.tif") as src:
        assert src.tags()["target_crs_epsg_code"] == "5773"
        x, y = (~src.transform) * (stations.lon.values, stations.lat.values)
        N = map_coordinates(src.read(1), [y - 0.5, x - 0.5], order=1)
    records = []
    with rio.open(mosaic) as src:
        for s, n in zip(stations.itertuples(), N):
            col, row = (~src.transform) * (s.lon, s.lat)
            lat = np.radians(s.lat)
            dx = (
                111320
                * np.cos(lat)
                / (1200 * np.sqrt(1 - 0.00669438 * np.sin(lat) ** 2))
            )
            dy = 110574 / (1200 * (1 - 0.00669438 * np.sin(lat) ** 2) ** 1.5)
            w, h = int(15000 / dx) + 2, int(15000 / dy) + 2
            c, r = int(col) - w, int(row) - h
            win = Window(c, r, w * 2 + 1, h * 2 + 1)
            if (
                c >= 0
                and r >= 0
                and c + win.width <= src.width
                and r + win.height <= src.height
            ):
                a = src.read(1, window=win)
            else:
                a = src.read(1, window=win, boundless=True, fill_value=nod)
            X = (np.arange(a.shape[1]) + c + 0.5 - col) * dx
            Y = (row - np.arange(a.shape[0]) - r - 0.5) * dy
            x, y = np.meshgrid(X, Y)
            d2 = x * x + y * y
            valid = a != nod
            m = valid & (d2 <= 150**2)
            weight = np.maximum(1 - abs(x[m]) / dx, 0) * np.maximum(
                1 - abs(y[m]) / dy, 0
            )
            if weight.sum() > 0:
                z = np.average(a[m], weights=weight)
                offset = 0.0
            elif valid.any():
                pos = np.argmin(np.where(valid, d2, np.inf))
                offset = np.sqrt(d2.flat[pos])
                z = float(a.flat[pos]) if offset <= 300 else np.nan
            else:
                z = np.nan
                offset = np.nan
            rec = dict(
                station=s.station,
                role=s.role,
                dem_egm96=z,
                geoid_m=n,
                offset_m=offset,
                dh_m=s.height - n - z,
            )
            for km in [1, 5, 15]:
                circle = d2 <= (km * 1000) ** 2
                m = valid & circle
                rec[f"fraction_{km}"] = m.sum() / circle.sum()
                if m.sum() < 10:
                    continue
                v = a[m].astype(float)
                xx, yy = x[m], y[m]
                design = np.column_stack([xx, yy, np.ones_like(xx)])
                slope = np.linalg.lstsq(design, v, rcond=None)[0]
                rec.update(
                    {
                        f"east_{km}": slope[0],
                        f"north_{km}": slope[1],
                        f"relief_{km}": v.std(),
                        f"tpi_{km}": z - v.mean(),
                        f"mean_{km}": v.mean(),
                    }
                )
            records.append(rec)
    tab = pd.DataFrame(records)
    tab.to_csv(root / "station_terrain.csv", index=False)
    geo = np.load(root.parent / "data_v1/geometry.npz")
    fields = [k for k in tab if k not in ("station", "role", "dh_m", "geoid_m")]
    arrays = {"fields": np.array(fields)}
    for role in ("train", "dev"):
        ids = geo[role + "_ids"]
        sub = tab[tab.role == role].set_index("station").loc[ids]
        assert len(sub) == len(ids) and sub.index.is_unique
        arrays[role] = sub[fields].values.astype("f4")
        arrays[role + "_ids"] = ids
        arrays[role + "_finite"] = np.isfinite(arrays[role])
        arrays[role + "_direct"] = sub.offset_m.values == 0
        arrays[role + "_support"] = (
            sub[["fraction_1", "fraction_5", "fraction_15"]].values >= 0.5
        )
    np.savez_compressed(root / "terrain_sidecar.npz", **arrays)
    print(
        tab[["offset_m", "dh_m", "fraction_1", "fraction_5", "fraction_15"]].describe()
    )
    print(tab.loc[tab.offset_m != 0, ["station", "offset_m"]].head(12))
    print(tab.dh_m.abs().quantile([0.5, 0.95]))


if __name__ == "__main__" and "features" in sys.argv:
    features()


def verify():
    geoid()
    geo = np.load(root.parent / "data_v1/geometry.npz")
    a = np.load(root / "terrain_sidecar.npz")
    tab = pd.read_csv(root / "station_terrain.csv")
    for role in ("train", "dev"):
        assert np.array_equal(a[role + "_ids"], geo[role + "_ids"])
        assert np.array_equal(a[role + "_finite"], np.isfinite(a[role]))
        assert np.allclose(
            a[role],
            tab[tab.role == role]
            .set_index("station")
            .loc[a[role + "_ids"], a["fields"]]
            .values,
            equal_nan=True,
        )
    with rio.open(mosaic) as src:
        assert src.shape == (30000, 18000) and src.crs.to_epsg() == 4326
        assert tuple(src.bounds) == (-125, 25, -110, 50)
        count = sum(
            int((src.read(1, window=w) != nod).sum()) for _, w in src.block_windows(1)
        )
        assert count == pd.read_csv(out / "tiles.csv").valid.sum()
    report = dict(
        sha256=digest(mosaic),
        egm96=digest(root / "us_nga_egm96_15.tif"),
        valid=count,
        stations=len(tab),
        direct=int((tab.offset_m == 0).sum()),
        missing=int(tab.dem_egm96.isna().sum()),
        median_abs_m=tab.dh_m.abs().median(),
        p95_abs_m=tab.dh_m.abs().quantile(0.95),
        low_support=[int((tab[f"fraction_{k}"] < 0.5).sum()) for k in (1, 5, 15)],
    )
    print(report)
    (out / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__" and "verify" in sys.argv:
    verify()
