"""Select unscored western sites from location catalogues without reading wet-delay series."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
US = HERE.parent
H = US / "20261224_horizon90"
sys.path.insert(0, str(H))
from extra import attributes, project, META, SOURCES, sha, dump  # noqa: E402
from products import properties  # noqa: E402


def xyz(df):
    la, lo = np.deg2rad(df.lat.values), np.deg2rad(df.lon.values)
    k = 6378.137 / np.sqrt(1 - 0.0066943799901413165 * np.sin(la) ** 2)
    return np.c_[
        k * np.cos(la) * np.cos(lo),
        k * np.cos(la) * np.sin(lo),
        k * (1 - 0.0066943799901413165) * np.sin(la),
    ]


def enrol():
    catalogue = pd.read_csv(
        SOURCES / "holdings", sep=r"\s+", usecols=list(range(11)), dtype={"Sta": str}
    )
    catalogue = catalogue.rename(columns={"Sta": "station"})
    exact = pd.read_csv(
        SOURCES / "nglllh",
        sep=r"\s+",
        names=["station", "lat", "lon", "height"],
        dtype={"station": str},
    )
    exact.lon = (exact.lon + 180) % 360 - 180
    f = catalogue[["station", "Dtbeg", "Dtend", "NumSol"]].merge(
        exact, on="station", validate="one_to_one"
    )
    f = f[
        f.lat.between(32, 49)
        & f.lon.between(-125, -110)
        & f.station.str.fullmatch("[A-Z0-9]{4}")
        & (f.Dtbeg < "2025-01-01")
        & (f.Dtend >= "2025-12-01")
        & (f.NumSol >= 300)
    ].copy()
    paths = [
        H / "station_geometry.csv",
        H / "sonde_sites.csv",
        H / "spatial_sites.csv",
        US / "20261225_transfer90/sonde_geometry.csv",
        *[
            US / ("20261225_" + nm) / "sites.csv"
            for nm in ("transfer90", "calendar90", "pacific90", "recentered_response")
        ],
    ]
    pairs = US / "20261225_sonde_matching/pairs.csv"
    citation = US / "20261225_forecast_evidence/station_sources.csv"
    used = pd.concat(
        [
            pd.read_csv(
                x,
                usecols=["station", "lat", "lon"],
                dtype={"station": str},
                keep_default_na=False,
            )
            for x in [*paths, META]
        ]
        + [
            pd.read_csv(pairs, usecols=["receiver", "lat", "lon"])
            .dropna()
            .rename(columns={"receiver": "station"})
        ],
        ignore_index=True,
    )
    root = Path.cwd().resolve()
    ledger = {
        f.resolve().relative_to(root).as_posix(): sha(f)
        for f in [
            *paths,
            META,
            pairs,
            citation,
            SOURCES / "nglllh",
            SOURCES / "holdings",
        ]
    }
    denied = set(used.station) | set(
        pd.read_csv(citation, dtype={"station": str}, keep_default_na=False).station
    )
    f = f.sort_values("station")
    n0 = len(f)
    f = f[~f.station.isin(denied)].copy()
    n1 = len(f)
    old = used[used.lat.between(30, 51) & used.lon.between(-127, -108)]
    f["prior_km"] = cKDTree(xyz(old)).query(xyz(f))[0]
    f = f[f.prior_km > 5].reset_index(drop=True)
    ref = properties("references")
    f["reference_km"] = cKDTree(project(ref)).query(project(f))[0]
    # Resolve nearby aliases with a fixed position-only ordering.
    coords = xyz(f)
    keep = []
    for i in np.random.default_rng(2026122507).permutation(len(f)):
        if not keep or np.linalg.norm(coords[keep] - coords[i], axis=1).min() >= 5:
            keep.append(int(i))
    pick = f.iloc[sorted(keep)].copy().reset_index(drop=True)
    assert pick.station.is_unique and set(pick.station).isdisjoint(denied)
    geo = attributes(pick)
    assert np.isfinite(geo.select_dtypes("number").values).all()
    file = HERE / "queries.csv"
    buf = geo.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    if file.exists():
        assert file.read_bytes() == buf
    else:
        file.write_bytes(buf)
    info = dict(
        inputs=ledger,
        selected_sha=sha(file),
        screened=n0,
        distinct_codes=n1,
        outside_5km=len(f),
        selected=len(geo),
        prior_min_km=float(geo.prior_km.min()),
        mutual_min_km=float(cKDTree(xyz(geo)).query(xyz(geo), k=2)[0][:, 1].min()),
        n_reference=len(ref),
        nearest_reference_quantiles=geo.reference_km.quantile(
            [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
    )
    print({k: v for k, v in info.items() if k != "inputs"})
    if not (HERE / "sampling.json").exists():
        dump(info, HERE / "sampling.json")
    else:
        import json

        assert json.loads((HERE / "sampling.json").read_bytes()) == info


if __name__ == "__main__":
    enrol()
