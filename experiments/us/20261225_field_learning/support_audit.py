"""Audit observation support without looking at any evaluation outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from domain import GF, HERE, STORE, digest, dump, frame, inputs, read, table
from geostatistics import FILE
from western_credits import PREFIX

BASE = GF / "data_v1"
CONTRACT = GF / "tongji_v3/formal_01/contract.json"
QUANTILES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
KEYS = ["min", "p10", "q1", "median", "q3", "p90", "max"]


def summary(a):
    a = np.asarray(a)
    assert np.isfinite(a).all()
    return dict(zip(KEYS, np.quantile(a, QUANTILES)))


def profiles(g):
    return {
        "height_m": 3000 * g[:, 2],
        "slope_percent": 10 * np.linalg.norm(g[:, 3:5], axis=1),
        "roughness_m": 500 * g[:, 5],
        "antenna_grid_gap_m": 1000 * g[:, 6],
        "coast_km": 500 * g[:, 7],
    }


def study():
    cat = read(BASE / "source_audit.json")
    split = read(CONTRACT)["split"]
    df = pd.read_csv(BASE / "split.csv", dtype={"station": str})
    tr = df[df.role == "train"].reset_index(drop=True)
    train = tr.iloc[split["fit"]]
    assert set(train.physical_group).isdisjoint(
        tr.iloc[split["calibration"]].physical_group
    )
    validate = df[df.role == "dev"]
    with np.load(BASE / "geometry.npz") as a:
        np.testing.assert_array_equal(a["train_ids"], tr.station)
        np.testing.assert_array_equal(a["dev_ids"], validate.station)
        g = a["train"][split["fit"]]
        d = a["dev"]
    header = read(BASE / "sources.json")
    names = set(train.station)
    rows = [v for v in header if v["station"] in names]
    assert len(rows) == len(train) and {v["station"] for v in rows} == names
    expected = [
        "SOFTWARE           Bernese GNSS Software Version 5.2",
        "INPUT              CAS_AIR ZTD Solution and ERA5",
        "SAMPLING TROP                                   3600",
    ]
    for row in rows:
        assert set(expected) <= set(row["header"])
    sample = inputs()
    src, q = frame()
    np.testing.assert_array_equal(src.station, sample["refs"])
    np.testing.assert_array_equal(q.station, sample["names"])
    assert set(src.station) == set(tr.iloc[split["layouts"]["20261210_0.2"]].station)
    assert set(src.station) <= names
    assert set(q.station).isdisjoint(df.station)
    statics = []
    for group, geo, f in [
        ("fit", g, train),
        ("development", d, validate),
        ("reference", sample["g"], src),
        ("query", sample["q"], q),
    ]:
        assert geo.shape == (len(f), 8)
        np.testing.assert_allclose(3000 * geo[:, 2], f.height, atol=0.001)
        for feature, v in profiles(geo.astype(float)).items():
            statics.append(dict(group=group, n=len(f), feature=feature, **summary(v)))
    ts = sample["ts"] - sample["start"]
    mask = np.isfinite(sample["z"])
    ok = mask[ts]
    # Cumulative counts over all members avoid materialising 2,676 x 337 x 182.
    elapsed = np.vstack([np.zeros((1, mask.shape[1]), dtype=int), mask.cumsum(0)])
    have = (elapsed[ts + 1] - elapsed[ts + 1 - 168]) > 0
    prior = (elapsed[ts] - elapsed[ts - 168]) > 0
    assert np.all(~ok | have)
    xy = cdist(sample["q"][:, :2], sample["g"][:, :2]) * 1000
    with np.load(FILE) as bank:
        np.testing.assert_array_equal(bank["count"], ok.sum(1))
        for i in range(len(ok)):
            near = np.min(xy[:, ok[i]], axis=1)
            np.testing.assert_allclose(near, bank["km"][i], rtol=1e-6)
        measured = bank["km"]
        interior = bank["interior"].astype(bool)
        active = bank["within100"]
        nominal = xy.min(1)
        assert np.all(measured + 0.001 >= nominal)
        report = []
        dates = pd.DatetimeIndex(sample["ts"].astype("datetime64[h]"))
        for group in ["full", *np.unique(dates.strftime("%Y-%m"))]:
            keep = (
                (dates.strftime("%Y-%m") == group)
                if group != "full"
                else np.ones(len(ts), bool)
            )
            record = dict(
                window=group,
                issues=int(keep.sum()),
                proposals=int(keep.sum() * len(q)),
                ever=int(ok[keep].any(0).sum()),
                all=int(ok[keep].all(0).sum()),
                masks=len(np.unique(ok[keep], axis=0)),
                reports_min=ok[keep].sum(1).min(),
                reports_median=np.median(ok[keep].sum(1)),
                reports_max=ok[keep].sum(1).max(),
                recent_min=have[keep].sum(1).min(),
                recent_max=have[keep].sum(1).max(),
                valid_updates=np.mean((ok[keep] & prior[keep]).sum(1)),
                interior_fraction=interior[keep].mean(),
                local_gap_fraction=(active[keep] == 0).mean(),
                nearest_observed=bank["scheduled_nearest_observed"][keep].mean(),
                **{f"km_{k}": v for k, v in summary(measured[keep]).items()},
            )
            report.append(record)
    table(PREFIX / "static.csv", pd.DataFrame(statics))
    table(PREFIX / "coverage.csv", pd.DataFrame(report))
    groups = train.groupby("physical_group").lat
    record = dict(
        counts=cat["role_counts"],
        catalogue=cat["region_headers"],
        included=cat["eligible"],
        before_reserved=len(tr),
        reserved=len(split["calibration"]),
        fit=len(train),
        fit_groups=len(set(train.physical_group)),
        checked_headers=len(rows),
        header_fields=expected,
        southern_groups=int((groups.max() <= 37.25).sum()),
        northern_groups=int((groups.min() >= 38.25).sum()),
        southern_queries=int((q.lat < 37.75).sum()),
        northern_queries=int((q.lat >= 37.75).sum()),
        queries=len(q),
        nominal_km=summary(nominal),
        members=len(src),
        reference_groups=int(
            train.loc[train.station.isin(src.station), "physical_group"].nunique()
        ),
        outside_always=int((~interior.any(0)).sum()),
        inside_always=int(interior.all(0).sum()),
        hashes={
            p.name: digest(p)
            for p in [
                CONTRACT,
                BASE / "split.csv",
                BASE / "sources.json",
                BASE / "geometry.npz",
                BASE / "source_audit.json",
                FILE,
                STORE / "references.npz",
                HERE / "queries.csv",
                PREFIX / "static.csv",
                PREFIX / "coverage.csv",
                Path(__file__),
            ]
        },
    )
    dump(PREFIX / "audit.json", record)
    print(report[0])
    print("Always in/out", record["inside_always"], record["outside_always"])


if __name__ == "__main__":
    study()
