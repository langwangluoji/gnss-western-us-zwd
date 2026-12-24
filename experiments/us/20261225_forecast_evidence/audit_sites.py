"""Mechanical separation audit using only frozen metadata, no target series."""

import sys

import numpy as np
import pandas as pd
from catalog import C, H, J, X, Y, Z, digest, load, read, table, write
from scipy.spatial.distance import cdist

sys.path[:0] = [str(Y), str(X), str(H)]
from casework import Frame
from networks import COHORTS, YEARS, frame, geo_km
from spec import Case


def check_cases(cases, q, r):
    assert len(cases) >= 1 and q.station.is_unique
    retained = []
    nominal = []
    names = []
    remote = r[r.region == "remote"]
    for k in cases:
        d = k.info()
        use = set(d["refs"])
        inputs = set(d["planned"])
        assert use <= inputs <= set(r.station)
        assert not set(d["names"]) & inputs
        assert set(d["names"]) == set(q.station)
        names.append(len(use))
        retained.append(use)
        nominal.append(inputs)
    assert len(set.union(*nominal)) == len(set.intersection(*nominal))
    p = r[r.station.isin(set.union(*nominal))]
    active = r[r.station.isin(set.union(*retained))]

    def sep(s):
        return cdist(geo_km(q), geo_km(s)).min(1)

    d = sep(p)
    return dict(
        first_year=cases[0].year,
        last_year=cases[-1].year,
        surfaces=len(cases),
        targets=len(q),
        planned=len(p),
        active_min=min(names),
        active_max=max(names),
        active_union=len(active),
        nearest_planned_km=d.min(),
        median_planned_km=np.median(d),
        nearest_active_km=sep(active).min(),
        between_2_and_5_km=int(np.sum((d >= 2) & (d < 5))),
        remote_sites=len(remote),
        nearest_remote_km=sep(remote).min() if len(remote) else None,
    )


def original():
    h = read(H / "station_geometry.csv")
    train = h[h.role == "train"].reset_index(drop=True)
    dev = h[h.role == "dev"]
    test = h[h.role == "test"]
    assert h.station.is_unique
    assert not set(test.physical_group) & set(pd.concat([train, dev]).physical_group)
    layout = load(H / "layouts.json")
    ids = layout["layouts"]["20261210_0.2"]
    assert set(ids) <= set(layout["fit"])
    r = train.iloc[ids].copy().assign(region="west")
    assert set(r.station) == set(
        read(H / "input_ngl.csv").query("role=='references'").site
    )
    return train, dev, test, r, train.iloc[layout["fit"]]


def nearest(left, right):
    return cdist(geo_km(left), geo_km(right)).min(1)


def run():
    train, dev, test, r, fit = original()
    years = range(2022, 2026)
    ss = {
        k: read(p / "sites.csv")
        for k, p in zip(("transfer", "calendar", "pacific"), (X, C, J))
    }
    all_refs = pd.concat(
        [r, *[v[v.role == "reference"] for v in ss.values()]], ignore_index=True
    )
    recent = pd.concat([fit, dev, all_refs], ignore_index=True).drop_duplicates(
        "station"
    )
    full = pd.concat([train, dev, all_refs], ignore_index=True).drop_duplicates(
        "station"
    )
    assert all_refs.station.is_unique
    all_sonde = read(X / "sonde_geometry.csv")

    def main_cases(k):
        return [Case(k, y) for y in years]

    new = read(H / "spatial_sites.csv")
    items = [
        ("western", "west", "original", main_cases("original"), test),
        ("western", "west", "additional", main_cases("additional"), new),
        (
            "western",
            "west",
            "balloon",
            main_cases("balloon"),
            read(H / "sonde_sites.csv"),
        ),
    ]
    for group, region in COHORTS:
        f = ss[group]
        q = f[(f.role == "target") & (f.region == region)]
        cases = [frame(group, region, y) for y in YEARS]
        items.append((group, region, "target", cases, q))
    for reg in ("east", "japan"):
        q = all_sonde[all_sonde.region == reg]
        cases = [Frame(reg, "sonde", y) for y in YEARS]
        items.append(("transfer", reg, "balloon", cases, q))
    gnss = []
    rows = []
    for group, reg, kind, cases, q in items:
        ref = all_refs[all_refs.region == reg]
        if group == "pacific":
            ref = all_refs[all_refs.region.isin([reg, "remote"])]
        rec = check_cases(cases, q, ref)
        assert rec["nearest_planned_km"] > 2.0
        if kind != "balloon":
            assert not set(q.station) & set(full.station)
            gnss.append(
                q[["station", "lat", "lon", "height"]].assign(
                    panel=group, region=reg, kind=kind
                )
            )
        prior = nearest(q, full)
        rows.append(
            dict(
                study=group,
                region=reg,
                kind=kind,
                **rec,
                minimum_to_source_pool_km=prior.min(),
                minimum_fit_dev_ref_km=nearest(q, recent).min(),
                source_pool_within_2km=int((prior < 2.0).sum()),
            )
        )
    out = pd.DataFrame(rows)
    z = pd.concat(gnss, ignore_index=True)
    assert len(z) == z.station.nunique() == 930 and (nearest(z, full) > 2.0).all()
    coords = geo_km(z)
    g = cdist(coords, coords)
    np.fill_diagonal(g, np.inf)
    i, j = np.nonzero(np.triu(g < 2, 1))
    aliases = pd.DataFrame(
        dict(a=z.station.to_numpy()[i], b=z.station.to_numpy()[j], distance_km=g[i, j])
    )
    assert set(aliases.a) | set(aliases.b) <= set(test.station)
    summary = dict(
        inputs={
            p.name: digest(p)
            for p in (
                H / "layouts.json",
                H / "station_geometry.csv",
                H / "spatial_sites.csv",
                H / "sonde_sites.csv",
                X / "sonde_geometry.csv",
            )
        },
        groups={
            p.parent.name: digest(p)
            for p in [X / "sites.csv", C / "sites.csv", J / "sites.csv"]
        },
        panels=table(Z / "separation.csv", out),
        aliases=table(Z / "target_pairs.csv", aliases),
        code=digest(Z / "audit_sites.py"),
        total_gnss=len(z),
        total_radiosondes=int(out.query("kind=='balloon'").targets.sum()),
        held_physical_groups=int(test.physical_group.nunique()),
        primary_identifiers=len(test),
        reference_identifiers=len(all_refs),
        candidate_source_identifiers=len(full),
        nearest_eligible_pool_km=float(nearest(z, full).min()),
        nearby_pairs=len(aliases),
        interpretation="Distances are chords between zero-ellipsoidal-height WGS84 coordinates. The source pool includes all 1028 original training identifiers, 223 development identifiers and every GNSS reference code, including unused candidates. Extra remote sites apply only to the Pacific experiment. Sounding validation locations can be near a receiver used in historical fitting. These receivers are excluded from the corresponding issue network by the 2 km rule.",
    )
    write(Z / "separation.json", summary)
    print(
        out[
            [
                "study",
                "region",
                "kind",
                "targets",
                "planned",
                "active_min",
                "active_max",
                "nearest_planned_km",
                "median_planned_km",
                "source_pool_within_2km",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(aliases)


if __name__ == "__main__":
    run()
