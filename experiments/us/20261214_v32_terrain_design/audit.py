"""Geometry-only paired path audit. No observations or targets are opened."""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial.distance import cdist

root = Path("artifacts/ground_field_v2")
out = Path(__file__).parent
plan = np.load(root / "v31_calibration/formal_design.npz")
geo = np.load(root / "data_v1/geometry.npz")
table = pd.read_csv(
    root / "data_v1/split.csv", dtype={"station": str}, keep_default_na=False
)
stations = table.set_index("station").loc[geo["train_ids"]]
xy = stations[["lon", "lat"]].to_numpy()
p = geo["train"][:, :2].astype(float) * 1000
rng = np.random.default_rng(3201)


def sample(a, b, steps, src, image):
    t = np.linspace(0, 1, steps + 1)
    lon, lat = xy[a, :, None] * (1 - t) + xy[b, :, None] * t
    x, y = (~src.transform) * (lon, lat)
    z = image[
        y.astype(int).clip(0, src.height - 1), x.astype(int).clip(0, src.width - 1)
    ].astype(float)
    ok = (z != src.nodata) & (x >= 0) & (y >= 0) & (x < src.width) & (y < src.height)
    if not (ok[0] and ok[-1] and ok.mean() >= 0.75):
        return np.nan
    return (z - z[0] * (1 - t) - z[-1] * t)[ok].max()


def main():
    rows = []
    with rasterio.open(root / "dem_v1/west_srtm_3s.tif") as src:
        image = src.read(1)
        for kind in ["station", "query"]:
            edges = set()
            for k in range(6):
                c = plan[f"c_{k}_182"]
                q = plan[f"q_{k}"] if kind == "query" else c
                d = cdist(p[q], p[c])
                for a, order in zip(q, np.argsort(d, axis=1)):
                    chosen = [b for b in c[order] if a != b][:96]
                    edges.update(tuple(sorted((int(a), int(b)))) for b in chosen)
            ends = np.array(sorted(edges))
            dist = np.linalg.norm(p[ends[:, 0]] - p[ends[:, 1]], axis=1)
            for lo, hi in [(0, 10), (10, 50), (50, 100), (100, 200), (200, 500)]:
                ids = np.flatnonzero((dist >= lo) & (dist < hi) & (dist > 0))
                picks = rng.choice(ids, min(len(ids), 250), replace=False)
                vals = []
                for ix in picks:
                    a, b = ends[ix]
                    steps = [32] + [
                        int(np.ceil(dist[ix] / km)) for km in [1, 0.25, 0.09]
                    ]
                    steps.insert(3, max(32, steps[2]))
                    vals.append([sample(a, b, n, src, image) for n in steps])
                v = np.asarray(vals).reshape(-1, 5)
                use = v[np.isfinite(v).all(axis=1)]
                if not len(use):
                    raise ValueError("No matched profiles")
                for j, label in enumerate(["33pts", "1km", "250m", "dense"]):
                    diff = use[:, 4] - use[:, j]
                    rows.append(
                        dict(
                            kind=kind,
                            lo=lo,
                            hi=hi,
                            candidates=len(ids),
                            sample=len(v),
                            matched=len(use),
                            method=label,
                            mae_m=np.abs(diff).mean(),
                            p90_abs_m=np.quantile(np.abs(diff), 0.9),
                            under100_n=int((diff >= 100).sum()),
                            over100_n=int((diff <= -100).sum()),
                        )
                    )
    df = pd.DataFrame(rows)
    assert len(df) == 40
    df.to_csv(out / "profiles.csv", index=False, float_format="%.3f")
    print(df.query("kind=='query'").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
