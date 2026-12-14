"""Static terrain cache for the twelve-arm screen. Never load test coordinates."""

import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter as box
from scipy.signal import find_peaks
from v32_prepare import ROOT, DATA, CFG, CACHE, profiles

RUN = ROOT / "terrain_r1"
OUT = Path("experiments/us/20261214_v32_terrain_design")
SPEC = json.loads((OUT / "design.json").read_bytes())


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def patch(img, x, y, lat, nodata):
    dx = 111320 * np.cos(np.deg2rad(lat)) / 1200
    dy = 110900 / 1200
    parts = []
    for step in SPEC["patch_spacing_m"]:
        # Box prefilter independently in the two physical directions.
        r, c = int(np.ceil(17 * step / dy)) + 2, int(np.ceil(17 * step / dx)) + 2
        z = img[max(0, y - r) : y + r + 1, max(0, x - c) : x + c + 1].astype(float)
        z = np.pad(
            z,
            (
                (max(0, r - y), max(0, y + r + 1 - img.shape[0])),
                (max(0, c - x), max(0, x + c + 1 - img.shape[1])),
            ),
            constant_values=nodata,
        )
        size = (round(step / dy), round(step / dx))
        iy = r + np.rint(np.arange(-16, 17) * step / dy).astype(int)
        ix = c + np.rint(np.arange(-16, 17) * step / dx).astype(int)

        def avg(a):
            return box(a.astype(float), size)[np.ix_(iy, ix)]

        support = avg(z != nodata)
        a = avg(np.where(z == nodata, 0, z)) / support.clip(1e-6)
        m = support >= 0.5
        m &= m.mean() >= 0.5 and m[16, 16] and img[y, x] != nodata
        a = np.where(m, a, 0.0)
        n = box(m.astype(float), 3).clip(1e-6)
        relief = np.sqrt(np.maximum(0, box(a * a, 3) / n - (box(a, 3) / n) ** 2))
        grad = []
        for dim in (1, 0):
            sides = []
            for k in (1, -1):
                good = np.roll(m, k, dim)
                good[:, 0 if k == 1 else -1] = (
                    False if dim == 1 else good[:, 0 if k == 1 else -1]
                )
                if dim == 0:
                    good[0 if k == 1 else -1] = False
                sides.append(np.where(good, np.roll(a, k, dim), a))
            grad.append((sides[1] - sides[0]) / (2 * step))
        parts.append(
            np.stack([(a - a[16, 16]) / 500, grad[0], -grad[1], relief / 200, m]) * m
        )
    return np.stack(parts).astype("f")


def describe(z, km, nodata):
    valid = z != nodata
    if not (valid[0] and valid[-1] and valid.mean() >= 0.75):
        return np.zeros(8)
    f = np.linspace(0, 1, len(z))
    v = z - z[0] * (1 - f) - z[-1] * f
    top = v[valid].max()
    loc = f[valid & np.isclose(v, top)].mean()
    delta = np.diff(z)[valid[1:] & valid[:-1]]
    peaks = 0
    for part in (
        np.split(v, np.flatnonzero(np.diff(valid)) + 1) if not valid.all() else [v]
    ):
        if len(part) > 2 and part[0] > -20000:
            peaks += len(find_peaks(part, height=100, prominence=50)[0])
    return np.array(
        [
            top / 1000,
            z[valid].std() / 500,
            1,
            loc - 0.5,
            np.maximum(delta, 0).sum() / 10000,
            np.maximum(-delta, 0).sum() / 10000,
            valid.mean(),
            peaks / 10,
        ]
    )


def profile(img, coords, a, b, km, nodata):
    n = max(32, int(np.ceil(km * 4)))
    t = np.arange(n + 1) / n
    x, y = coords[a, :, None] * (1 - t) + coords[b, :, None] * t
    return describe(img[y.astype(int), x.astype(int)].astype(float), km, nodata)


def build():
    RUN.mkdir(exist_ok=True)
    file = ROOT / "dem_v1/west_srtm_3s.tif"
    assert checksum(file) == SPEC["dem_sha256"]
    geo = np.load(DATA / "geometry.npz")
    idx = np.r_[geo["train_ids"], geo["dev_ids"]]
    tab = (
        pd.read_csv(DATA / "split.csv", dtype={"station": str}, keep_default_na=False)
        .set_index("station")
        .loc[idx]
    )
    xy = tab[["lon", "lat"]].to_numpy()
    g = np.vstack([geo["train"], geo["dev"]])
    plan = np.load(ROOT / "v31_calibration/formal_design.npz")
    layouts = [c for k, c in CFG["split"]["layouts"].items() if k.endswith("_0.2")]
    need = np.zeros((len(g), len(g)), bool)
    cut = int(np.datetime64("2019-01-01", "h").astype(int))
    for k in range(9):
        c = plan[f"c_{k}_182"] if k < 6 else np.array(layouts[k - 6])
        q = plan[f"q_{k}"] if k < 6 else np.arange(len(geo["dev"])) + len(geo["train"])
        blk = np.load(CACHE / f"block{k}.npz")
        t = blk["issue"]
        assert max(t) + 6 < cut if k < 6 else min(t) >= cut and max(t) + 6 < cut + 8760
        assert set(c) <= set(CFG["split"]["fit"]) and (
            k >= 6 or set(q) <= set(CFG["split"]["fit"])
        )
        assert not set(tab.iloc[c].physical_group) & set(tab.iloc[q].physical_group)
        assert np.array_equal(blk["geo"], g[c]) and np.array_equal(blk["query"], g[q])
        need[np.ix_(np.r_[c, q], c)] = True
        np.savez(RUN / f"ids{k}.npz", c=c, q=q)
    with rasterio.open(file) as src:
        img = src.read(1)
        coords = np.stack((~src.transform) * (xy[:, 0], xy[:, 1]), 1)
        assert (coords >= 0).all() and (coords < [src.width, src.height]).all()
        patches = np.stack(
            [
                patch(img, int(x), int(y), lat, src.nodata)
                for (x, y), lat in zip(coords, xy[:, 1])
            ]
        )
        np.save(RUN / "patch.npy", patches)
        i, j = np.where(np.triu(need | need.T, 1))
        print("profile count", len(i), flush=True)
        edges = np.zeros((*need.shape, 8), dtype="f")
        km = np.linalg.norm(g[i, :2] - g[j, :2], axis=1) * 1000
        for n, (a, b, d) in enumerate(zip(i, j, km)):
            e = profile(img, coords, a, b, d, src.nodata)
            edges[b, a] = e
            rev = e.copy()
            rev[3] *= -1
            rev[4:6] = e[5:3:-1]
            edges[a, b] = rev
            if n % 50000 == 0:
                print("edges", n, flush=True)
        assert np.isfinite(edges).all() and np.isfinite(patches).all()
        np.save(RUN / "edges.npy", edges)
        print("cached", len(i), flush=True)


if __name__ == "__main__":
    build()
