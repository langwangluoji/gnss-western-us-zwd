"""Post-issue scoring sensitivity at US points under a fixed geographic mask."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point, shape
from shapely.prepared import prep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from daily import OUT, sha, dump
from spec import Case, YEARS, PRIMARY
from verification import Panel, ENDPOINTS, save_table
from freeze import require_seal

NAME = "ne_10m_admin_0_countries.geojson"
URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    + NAME
)
DIGEST = "239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255"
METHODS = ("season", "harmonic", "twelve", "split", "persistence", "gru")
BANDS = ("D1", "D2-7", "D1-7", *PRIMARY)


def outline():
    p = OUT / "sources" / NAME
    if not p.exists():
        r = requests.get(URL, timeout=90)
        r.raise_for_status()
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(r.content)
    assert sha(p) == DIGEST
    return {
        s["properties"]["ADM0_A3"]: prep(shape(s["geometry"]))
        for s in json.loads(p.read_bytes())["features"]
        if s["properties"]["ADM0_A3"] in ["USA", "MEX", "CAN"]
    }


def grouped(p, groups):
    rows = []
    for key in METHODS:
        err = p.error(key)
        for ep in BANDS:
            j = ENDPOINTS.index(ep)
            valid = np.isfinite(err[..., j])
            e = np.where(valid, err[..., j], 0.0)
            n = valid.sum(0)
            for name, mask in groups.items():
                sub = (n > 0) & mask
                count = n[sub]
                if not sub.any():
                    continue
                x = e[:, sub]
                rows.append(
                    dict(
                        panel=p.case.name,
                        year=p.year,
                        sample=name,
                        model=key,
                        endpoint=ep,
                        sites=int(sub.sum()),
                        records=int(count.sum()),
                        rmse=np.sqrt((x**2).sum(0) / count).mean(),
                        bias=(x.sum(0) / count).mean(),
                        mae=(np.abs(x).sum(0) / count).mean(),
                    )
                )
    return rows


def main():
    require_seal()
    border = outline()
    ledger, rows = [], []
    for tag in ["original", "additional"]:
        q = Case(tag, YEARS[0]).query()
        zone = []
        for s in q.itertuples():
            country = next(
                (k for k, v in border.items() if v.covers(Point(s.lon, s.lat))),
                "outside_polygon",
            )
            zone.append(country)
            ledger.append(dict(panel=tag, station=s.station, location=country))
        us = np.array(zone) == "USA"
        years = []
        for year in YEARS:
            p = Panel(Case(tag, year))
            np.testing.assert_array_equal(p.names, q.station.to_numpy())
            years.append(p.keep()[..., ENDPOINTS.index("D1-90")].any(0))
        common = np.logical_and.reduce(years)
        groups = {
            "all": np.ones(len(us), bool),
            "us_polygon": us,
            "fixed_sites": common,
            "us_fixed": us & common,
        }
        for year in YEARS:
            rows.extend(grouped(Panel(Case(tag, year)), groups))
    d = pd.DataFrame(rows)
    g = d.groupby(["panel", "sample", "model", "endpoint"])
    summary = g[["rmse", "mae", "bias"]].mean()
    summary["station_years"] = g.sites.sum()
    summary["records"] = g.records.sum()
    summary["years"] = g.year.nunique()
    assert summary.years.eq(4).all()
    t = summary.reset_index()
    existing = pd.read_csv(HERE.parent / "evidence/windows_summary.csv")
    original = t.loc[t["sample"] == "all"]
    v = original.merge(
        existing,
        left_on=["panel", "model", "endpoint"],
        right_on=["region", "model", "endpoint"],
        validate="one_to_one",
    )
    assert len(v) == len(original)
    for metric in ["rmse", "mae", "bias"]:
        np.testing.assert_allclose(
            v[metric + "_x"], v[metric + "_y"], atol=1e-8, rtol=0
        )
    save_table(d, "border_years", HERE)
    save_table(t, "border_summary", HERE)
    save_table(pd.DataFrame(ledger), "border_sites", HERE)
    dump(
        dict(
            source=URL,
            sha256=DIGEST,
            scope="Post hoc. Restrict scoring only. Same reference history and frozen predictions. The US mask uses the Natural Earth 1:10m country outline. The fixed cohort requires eligibility for the first 90-day average in all four years. An unmatched coastline point is left unclassified.",
            original_rows_checked=len(v),
        ),
        HERE / "border.json",
    )
    print(
        t[t.panel.eq("original") & t.model.isin(["season", "split", "gru"])]
        .pivot(index=["sample", "model"], columns="endpoint", values="rmse")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
