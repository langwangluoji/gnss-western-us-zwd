"""Recheck the frozen NGL catalogue using only station metadata, never ZWD values."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "20261225_field_learning"


def xyz(frame):
    """Ellipsoid chord distances in km, as in the earlier enrolment."""
    lat, lon = np.deg2rad(frame[["lat", "lon"]].to_numpy()).T
    e2 = 0.0066943799901413165
    radius = 6378.137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return radius[:, None] * np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), (1 - e2) * np.sin(lat))
    )


def metadata():
    receipt = json.loads((PRIOR / "sampling.json").read_bytes())
    assert (
        sha256((PRIOR / "queries.csv").read_bytes()).hexdigest()
        == receipt["selected_sha"]
    )
    old = []
    blocked = set()
    for path, digest in receipt["inputs"].items():
        f = Path(path)
        assert sha256(f.read_bytes()).hexdigest() == digest
        if f.name == "holdings":
            coverage = pd.read_csv(
                f, sep=r"\s+", usecols=list(range(11)), dtype={"Sta": str}
            ).rename(columns={"Sta": "station"})
        elif f.name == "nglllh":
            geom = pd.read_csv(
                f,
                sep=r"\s+",
                names=["station", "lat", "lon", "height"],
                dtype={"station": str},
            )
            geom.lon = (geom.lon + 180) % 360 - 180
        elif f.name == "station_sources.csv":
            blocked.update(
                pd.read_csv(f, usecols=["station"], keep_default_na=False).station
            )
        else:
            key = "receiver" if f.name == "pairs.csv" else "station"
            rows = pd.read_csv(
                f,
                usecols=[key, "lat", "lon"],
                dtype={key: str},
                keep_default_na=key == "receiver",
            ).dropna()
            old.append(rows.rename(columns={key: "station"}))
    earlier = pd.concat(old, ignore_index=True)
    blocked.update(earlier.station)
    frame = coverage[["station", "Dtbeg", "Dtend", "NumSol"]].merge(
        geom, on="station", validate="one_to_one"
    )
    frame = frame[
        frame.station.str.fullmatch("[A-Z0-9]{4}")
        & frame.lat.between(25, 50)
        & frame.lon.between(-125, -110)
        & (frame.Dtbeg < "2025-01-01")
        & (frame.Dtend >= "2025-12-01")
        & (frame.NumSol >= 300)
    ]
    sub = frame[frame.lat.between(32, 49)]
    assert len(sub) == receipt["screened"]
    sub = sub[~sub.station.isin(blocked)]
    assert len(sub) == receipt["distinct_codes"]
    old_region = earlier[earlier.lat.between(30, 51) & earlier.lon.between(-127, -108)]
    sub = sub[cKDTree(xyz(old_region)).query(xyz(sub))[0] > 5]
    chosen = pd.read_csv(
        PRIOR / "queries.csv", dtype={"station": str}, keep_default_na=False
    )
    assert len(sub) == receipt["outside_5km"] and len(chosen) == receipt["selected"]
    assert set(chosen.station) <= set(sub.station)
    left = sub[~sub.station.isin(chosen.station)]
    distances = cKDTree(xyz(chosen)).query(xyz(left))[0]
    assert len(left) == 8 and distances.max() < 5

    # Extend just the catalogue check to the specified latitude bounds.
    split = Path("artifacts/ground_field_v2/data_v1/split.csv")
    audit = json.loads((PRIOR / "western_sources/audit.json").read_bytes())
    assert sha256(split.read_bytes()).hexdigest() == audit["hashes"]["split.csv"]
    stations = pd.read_csv(
        split, usecols=["station", "lat", "lon"], keep_default_na=False
    )
    used = pd.concat([earlier, chosen, stations], ignore_index=True)
    blocked.update(used.station)
    used = used[used.lat.between(24, 51) & used.lon.between(-126, -109)]
    possible = frame[~frame.station.isin(blocked)]
    possible = possible[cKDTree(xyz(used)).query(xyz(possible))[0] > 5]
    possible = possible.sort_values("station")
    coords = xyz(possible)
    keep = []
    for i in np.random.default_rng(2026122507).permutation(len(possible)):
        if not keep or np.linalg.norm(coords[keep] - coords[i], axis=1).min() >= 5:
            keep.append(int(i))
    spaced = possible.iloc[sorted(keep)]
    assert cKDTree(xyz(spaced)).query(xyz(spaced), k=2)[0][:, 1].min() >= 5
    assert not set(spaced.station).intersection(blocked)
    return dict(
        scope="Frozen 2025 catalogue screen only. No hourly series or candidate labels.",
        prior_outside_5km=len(sub),
        previously_selected=len(chosen),
        excluded_near_previous_selection=len(left),
        distance_range_km=[
            round(float(d), 5) for d in (distances.min(), distances.max())
        ],
        domain_25_50_screened=len(frame),
        domain_25_50_remaining_codes=len(possible),
        south_of_32=int((possible.lat < 32).sum()),
        north_of_49=int((possible.lat > 49).sum()),
        mutually_spaced=len(spaced),
        spaced_south_of_32=int((spaced.lat < 32).sum()),
        spaced_north_of_49=int((spaced.lat > 49).sum()),
        spaced_code_digest=sha256("\n".join(spaced.station).encode()).hexdigest(),
        status="Geometry only. Exposure to other work, permissions, product compatibility and hourly coverage require separate checks.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    output = json.dumps(metadata(), indent=2) + "\n"
    print(output)
    target = HERE / "site_metadata.json"
    if not target.exists():
        with target.open("xb") as file:
            file.write(output.encode())
    assert target.read_bytes() == output.encode()
