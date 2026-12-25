"""New locations for a reference-only test of drift in neural departures."""

from pathlib import Path
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

U = Path(__file__).resolve().parent
sys.path.insert(0, str(U.parent / "20261225_stable_cycle"))
from stable_design import (
    BASE,
    A,
    F,
    H,
    X,
    C,
    J,
    G,
    W,
    Y,
    Z,
    REGIONS,
    digest,
    load,
    read,
    table,
    write,
    frame,
    STORE as EARLIER,
    timeidx,
)
from catalog import identifiers
from transfer_setup import candidates, SOURCES, locations
from archive_design import geo_km
from bank import readgeo

STORE = Path(os.environ.get("NGL_CENTER_HOME", A / "center/cache"))
PERIOD = tuple(range(2019, 2027))
FULL = PERIOD[:-1]
SEED = 2026122504
AREAS = {
    "west": ("USA", 32, 49, -125, -110, 24),
    "east": ("USA", 34, 45, -88, -72, 64),
    "japan": ("JPN", 31, 45, 130, 146, 64),
}
NAMES = U / "sites.csv"
INFO = U / "sample.json"
STATIC = U / "geometry.csv"
SEALED = U / "seal.json"
PUB = U / "release_receipt.json"
PRIVATE = STORE / "released.json"
TARGETS = U / "outcome_inputs.json"
SCORES = U / "evidence"
HOLD = U / "target_sources.csv"


def unseen():
    if not __debug__:
        raise RuntimeError("Checks required")
    for key in [
        PUB,
        PRIVATE,
        TARGETS,
        SCORES,
        STORE / "outcomes",
        STORE / "assessment",
        U / "outcome_qc.csv",
    ]:
        if key.exists():
            raise RuntimeError("Keep the held results unchanged.")


def origins(y):
    assert y in PERIOD
    n = timeidx(f"{y+1}-01-01" if y < 2026 else "2026-12-01") - 90
    return np.arange(timeidx(f"{y}-01-01"), n)


def past():
    prior = [
        H / "station_geometry.csv",
        H / "spatial_sites.csv",
        X / "sites.csv",
        C / "sites.csv",
        J / "sites.csv",
        H / "sonde_sites.csv",
        X / "sonde_geometry.csv",
    ]
    previous = pd.concat(
        [read(f)[["station", "lat", "lon"]] for f in prior], ignore_index=True
    )
    pairs = read(G / "pairs.csv").query("receiver!=''")
    receivers = pairs[["receiver", "lat", "lon"]].rename(
        columns={"receiver": "station"}
    )
    used = pd.concat([previous, receivers], ignore_index=True)
    assert used.lat.notna().all() and used.lon.notna().all()
    return used, prior + [G / "pairs.csv"]


def generate():
    import shapely

    unseen()
    assert not SEALED.exists()
    active = load(X / "frame.json")
    assert active["holdings"] == digest(A / "sources/holdings") and active[
        "llh"
    ] == digest(A / "sources/nglllh")
    countries = json.loads((SOURCES / "countries").read_bytes())
    assert active["borders"] == digest(SOURCES / "countries")
    not_allowed = set(identifiers())
    used, ledger = past()
    tree = cKDTree(geo_km(used))
    f = candidates()
    f = (
        f[
            (~f.station.isin(not_allowed | set(used.station)))
            & (f.Dtbeg < "2019")
            & (f.Dtend > "2026-10-01")
            & (f.NumSol >= 0.75 * 365 * 7)
        ]
        .sort_values("station")
        .copy()
    )
    f["past_km"] = tree.query(geo_km(f))[0]
    f = f[f.past_km > 5.0]
    rows = []
    log = {}
    for j, key in enumerate(REGIONS):
        cc, lo, hi, l, b, count = AREAS[key]
        poly = next(
            x["geometry"]
            for x in countries["features"]
            if x["properties"]["ADM0_A3"] == cc
        )
        inside = shapely.contains_xy(
            shapely.from_geojson(json.dumps(poly)), f.lon.values, f.lat.values
        )
        pool = f[f.lat.between(lo, hi) & f.lon.between(l, b) & inside].copy()
        p = geo_km(pool)
        ii = np.random.default_rng(SEED + j).permutation(len(pool))
        take = []
        for i in ii:
            if not take or np.linalg.norm(p[take] - p[i], axis=1).min() >= 10:
                take.append(int(i))
            if len(take) >= count:
                break
        assert len(take) >= min(count, 15)
        q = pool.iloc[take].copy().sort_values("station")
        q["region"] = key
        q["role"] = "target"
        q["x"], q["y"] = (locations(q, key) * 1000).T
        q["nearest_km"] = cdist(geo_km(q), geo_km(frame(key, "reference"))).min(1)
        log[key] = dict(
            candidates=len(pool),
            requested=count,
            selected=len(q),
            min_old_km=float(q.past_km.min()),
            nearest_reference_km=float(q.nearest_km.min()),
            median_reference_km=float(q.nearest_km.median()),
        )
        assert log[key]["nearest_reference_km"] > 5.0
        rows.append(q)
    selected = pd.concat(rows, ignore_index=True)
    assert (
        selected.station.is_unique
        and cKDTree(geo_km(selected)).query(geo_km(selected), 2)[0][:, 1].min() >= 10.0
    )
    assert set(selected.station).isdisjoint(read(Z / "station_sources.csv").station)
    table(NAMES, selected)
    print(log)
    extra = ledger + [
        X / "frame.json",
        Z / "station_sources.csv",
        F / "eligibility.json",
        F / "reference_inputs.json",
        U / "design.json",
        U / "center_frame.py",
    ]
    meta = dict(
        areas=log,
        seed=SEED,
        source={p.relative_to(BASE).as_posix(): digest(p) for p in extra},
        inventory=digest(NAMES),
        years=list(PERIOD),
        count=len(selected),
        origin_days={y: len(origins(y)) for y in PERIOD},
    )
    write(INFO, meta)


def sites(reg=None):
    assert digest(NAMES) == load(INFO)["inventory"]
    v = read(NAMES)
    return v if reg is None else v[v.region == reg].reset_index(drop=True)


def geography():
    from terrain import get_static, PATH, COAST, POS

    unseen()
    meta = load(X / "geography.json")
    assert digest(PATH) == meta["dem"] and digest(COAST) == meta["coast"]
    parts = []
    for name in REGIONS:
        f = sites(name)
        values, spec = get_static(name, f)
        np.testing.assert_allclose(
            f[["x", "y"]].to_numpy() / 1e6, values[:, :2], atol=2e-7
        )
        assert spec == meta[name]
        f[list(POS)] = values
        f["coast_km"] = values[:, 7].astype(float) * 500
        parts.append(f)
    z = pd.concat(parts, ignore_index=True)
    assert (z.station == sites().station).all()
    print(table(STATIC, z))


def query(reg):
    q = pd.read_csv(STATIC, dtype={"station": str}, float_precision="round_trip")
    q = q[q.region == reg].reset_index(drop=True)
    assert q.station.tolist() == sites(reg).station.tolist()
    q["physical_group"] = ["new_center_" + s for s in q.station]
    return readgeo(q, "external")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "geography"])
    {"generate": generate, "geography": geography}[ap.parse_args().stage]()
