"""Consolidate product and attribution ledgers after all spatial releases.

Run offline from a checkout. The public page hashes can also be verified using
the local snapshots with --pages. Distinguish planned sites, retrieved files,
product versions, the number of selected identifiers and scored samples.
"""

import sys
import argparse
from pathlib import Path

import pandas as pd

DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(DEST.parent))
from catalog import (
    A,
    Z,
    H,
    EXP,
    BASE,
    ledgers,
    sources,
    read,
    digest,
    table,
    write,
    load,
)

F = EXP / "20261225_stable_cycle"
U = EXP / "20261225_recentered_response"
RELEASES = (F / "release_receipt.json", U / "release_receipt.json")
LISTS = (
    F / "reference_sources.csv",
    F / "target_sources.csv",
    U / "target_sources.csv",
)
META = (Z / "station_sources.csv", U / "citations.csv")


def union():
    original = sources()
    extra = []
    for p in LISTS:
        label = "stable" if p.parent == F else "recentered"
        d = read(p).rename(columns={"region": "group"})
        if label == "recentered":
            d["group"] += "_target"
        d["panel"] = label
        d["source"] = p.name
        assert not d.duplicated(["station", "year"]).any()
        assert (
            set(d.station) <= set(original.station)
            if label == "stable"
            else not (set(d.station) & set(original.station))
        )
        extra.append(d[original.columns])
    joined = pd.concat([original, *extra], ignore_index=True)
    assert joined.station.str.fullmatch(r"[A-Z0-9]{4}").all()
    valid = joined.status == 200
    assert joined.status.isin([200, 404]).all()
    assert joined[valid].sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert joined[valid].bytes.gt(0).all()
    assert not joined.loc[~valid, "sha256"].ne("").any()
    for rec in RELEASES:
        obj = load(rec)
        assert obj["seal"] == digest(rec.parent / "seal.json")
    return joined


def stations(t, pages=False):
    records = pd.concat([read(p) for p in META], ignore_index=True)
    assert records.station.is_unique and set(records.station) == set(t.station)
    records = records.drop(columns=["downloaded_years", "source_lists"])
    if pages:
        from attributions import station_links

        for row in records.itertuples():
            if row.page_status == 200:
                p = A / "station_pages" / (row.station + ".html")
                assert digest(p) == row.sha256
                assert set(
                    station_links(p.read_text(encoding="utf8", errors="replace"))
                ) == set(row.station_doi.split(" | ")) - {""}
            else:
                assert row.page_status == 404 and not row.station_doi and not row.sha256
    panel = t.copy()
    panel["assignment"] = panel.panel + "/" + panel["group"]
    used = panel[panel.status == 200]

    def labels(x):
        return " | ".join(sorted(set(x)))

    d = (
        panel.groupby("station")
        .agg(assignment=("assignment", labels), requested_years=("year", "nunique"))
        .join(
            used.groupby("station").agg(
                downloaded_years=("year", "nunique"),
                first_available=("year", "min"),
                last_available=("year", "max"),
                versions=("sha256", "nunique"),
            )
        )
        .reset_index()
    )
    for k in ["downloaded_years", "versions"]:
        d[k] = d[k].fillna(0).astype(int)
    for k in ["first_available", "last_available"]:
        d[k] = d[k].astype("Int64")
    return d.merge(records, on="station", validate="one_to_one").sort_values("station")


def distinct_dois(d):
    q = d.loc[
        d.station_doi != "", ["station", "station_doi", "downloaded_years"]
    ].copy()
    q["doi"] = q.station_doi.str.split(" | ", regex=False)
    q = q.explode("doi")
    q["key"] = q.doi.str.lower()
    assert q.key.str.fullmatch(r"10\.\d{4,9}/\S+").all()

    def collect(p):
        return " | ".join(sorted(p.station.unique()))

    output = []
    for _, s in q.groupby("key"):
        available = s[s.downloaded_years > 0]
        url = "https://doi.org/" + s.doi.iloc[0]
        output.append(
            dict(
                doi=s.doi.iloc[0],
                doi_url=url,
                listed=collect(s),
                downloaded=collect(available),
                listed_sites=s.station.nunique(),
                downloaded_sites=available.station.nunique(),
            )
        )
    return pd.DataFrame(output)


def report(pages=False):
    t = union()
    d = stations(t, pages)
    q = distinct_dois(d)
    used = t[t.status == 200]
    nu = used.drop_duplicates(["station", "year", "sha256"])
    multi = nu.groupby(["station", "year"]).size()
    by = (
        t.groupby(["panel", "group", "status"])
        .agg(
            first_year=("year", "min"),
            last_year=("year", "max"),
            stations=("station", "nunique"),
            files=("year", "size"),
            size_bytes=("bytes", "sum"),
        )
        .reset_index()
    )
    assert d.downloaded_years.sum() == len(multi) and d.versions.sum() == len(nu)
    assert (d.downloaded_years <= d.requested_years).all()
    files = [
        *LISTS,
        *META,
        *RELEASES,
        Path(__file__).resolve(),
        Z / "catalog.py",
        Z / "attributions.py",
        *(p for li in ledgers().values() for p in li),
    ]
    obj = dict(
        sources={p.relative_to(BASE).as_posix(): digest(p) for p in files},
        tables={
            k: table(DEST / (k + ".csv"), v)
            for k, v in [("stations", d), ("attribution", q), ("retrieval", by)]
        },
        planned_sites=len(d),
        sites_with_product=used.station.nunique(),
        requests=len(t),
        successes=len(used),
        missing=len(t) - len(used),
        distinct_station_years=len(multi),
        distinct_files=len(nu),
        multiple_versions=int((multi > 1).sum()),
        compressed_bytes=int(nu.bytes.sum()),
        station_pages=int(d.page_status.eq(200).sum()),
        pages_with_doi=int(d.station_doi.ne("").sum()),
        distinct_dois=len(q),
        sites_with_product_and_doi=int(
            (d.downloaded_years.gt(0) & d.station_doi.ne("")).sum()
        ),
        dois_with_product=int(q.downloaded_sites.gt(0).sum()),
        interpretation="Retrieval counts include reference and diagnostic stations, repeated products once in distinct counts and all successful downloads before quality checks. Station page DOIs retain both available and unavailable codes. Codes and nearby monuments need not be independent.",
    )
    print({k: v for k, v in obj.items() if isinstance(v, int)})
    print(write(DEST / "inventory.json", obj))
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", action="store_true")
    report(parser.parse_args().pages)
