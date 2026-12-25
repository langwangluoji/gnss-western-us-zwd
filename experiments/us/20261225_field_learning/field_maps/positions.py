"""Set the example times by reference records alone. Sample at stored grid elevations."""

import io, sys
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))
from domain import HERE, US, ROOT, STORE, digest, dump, immutable, table, inputs

sys.path.insert(0, str(US / "20261224_sonde19"))
from geometry19 import geometry, grid, coast, CRS

LOCAL = STORE / "maps"


def select(ts, z, start):
    i = ts - int(start)
    assert i.min() >= 6
    changes = np.abs(z[i].astype(float) - z[i - 6])
    n = np.isfinite(changes).sum(1)
    score = np.nanmedian(changes, axis=1)
    assert n.min() > 0 and np.all(np.isfinite(score))
    order = np.lexsort([ts, score])
    rows = []
    for p in (0.10, 0.50, 0.90, 0.99):
        rank = int(np.floor((len(ts) - 1) * p + 0.5))
        t = order[rank]
        rows.append(
            dict(
                fraction=p,
                idx=int(t),
                rank=rank + 1,
                hour=int(ts[t]),
                date=str(ts[t].astype("datetime64[h]")),
                median_change_mm=score[t],
                paired_refs=int(n[t]),
                current_refs=int(np.isfinite(z[i[t]]).sum()),
            )
        )
    return pd.DataFrame(rows)


def make():
    sample = inputs()
    rows = select(sample["ts"], sample["z"], sample["start"])
    print(rows.to_string(index=False))
    with np.load(grid) as a:
        la, lo = a["lat"], a["lon"]
        region = a["land"] & (la >= 32) & (la <= 49) & (lo >= -125) & (lo <= -110)
        df = pd.DataFrame({k: a[k][region] for k in ("lat", "lon", "x", "y", "height")})
        assert len(df) == 3155
        origin = a["origin"]
    site = geometry(df)
    np.testing.assert_allclose(
        site[:, :2] * 1.0e6, df[["x", "y"]], rtol=1.0e-6, atol=0.15
    )
    assert np.max(np.abs(site[:, 6])) == 0 and np.isfinite(site).all()
    # Exact descriptor agreement for the additional stations, without opening observations.
    coords = pd.read_csv(HERE / "queries.csv", dtype={"station": str})
    np.testing.assert_allclose(geometry(coords), sample["q"], rtol=2e-6, atol=2e-6)
    buf = io.BytesIO()
    np.savez(
        buf,
        q=site,
        xy=df[["x", "y"]].values,
        lat=df.lat.values,
        lon=df.lon.values,
        elevation=df.height.values,
        mask=region,
        origin=origin,
        idx=rows.idx.values,
        ts=rows.hour.values,
    )
    path = LOCAL / "grid.npz"
    immutable(path, buf.getvalue())
    table(DIR / "cases.csv", rows)
    files = [
        grid,
        coast / "ne_50m_coastline.geojson",
        US / "20261224_sonde19/geometry19.py",
        Path("research/engine/tools/terrain_diffusion/coast_features.py"),
        DIR / "positions.py",
        DIR / "plan.json",
        DIR / "cases.csv",
    ]
    dump(
        DIR / "geometry.json",
        dict(
            grid=digest(path),
            size=len(site),
            crs=CRS,
            reference=digest(STORE / "references.npz"),
            inputs={f.resolve().relative_to(ROOT).as_posix(): digest(f) for f in files},
        ),
    )


if __name__ == "__main__":
    make()
