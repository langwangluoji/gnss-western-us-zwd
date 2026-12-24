"""NGL station-page citations and data-source coverage for all GNSS product lists.

Retrieve public metadata only. Original pages and retry logs remain in the local
workspace. No personal contacts or raw observations are exported.
"""

import argparse
import csv
import html
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from catalog import (
    BASE,
    A,
    H,
    O,
    Z,
    digest,
    identifiers,
    ledgers,
    read,
    sources,
    table,
    write,
)

sys.path.insert(0, str(H))
import attribution

PAGES = A / "station_pages"
LEDGER = O / "station_pages.csv"
FIELDS = "station page_status station_doi ngl_source sha256".split()


def harvest(workers):
    ids = identifiers()
    O.mkdir(parents=True, exist_ok=True)
    prior = read(H / "station_citations.csv")
    known = set(prior.station)
    if LEDGER.exists():
        found = read(LEDGER)
        known |= set(found[found.page_status.astype(str).isin(["200", "404"])].station)
    todo = [k for k in ids if k not in known]
    print(len(ids), "stations", len(todo), "not in the metadata cache", flush=True)
    if not todo:
        return
    new = not LEDGER.exists()
    with (
        LEDGER.open("a", newline="", encoding="utf8") as f,
        ThreadPoolExecutor(workers) as pool,
    ):
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        for i, row in enumerate(pool.map(attribution.get, todo), 1):
            w.writerow(row)
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(i, row[:3], flush=True)


def station_links(document):
    # Retain only identifiers explicitly designated for the data. Some local pages
    # also contain articles on data processing and links to information sources.
    out = set()
    for line in html.unescape(document).splitlines():
        if not re.search(r"DOI\s+link\s+for\s+this\s+station", line, re.I):
            continue
        out.update(
            re.findall(
                r'https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s<>"\']+)', line, re.I
            )
        )
    return sorted(out)


def provenance():
    ids = identifiers()
    combined = pd.concat(
        [read(H / "station_citations.csv"), read(LEDGER)]
    ).drop_duplicates("station", keep="last")
    assert set(ids) == set(combined.station) and combined.station.is_unique
    inventory = sources()
    checked = []
    for p in combined.sort_values("station").itertuples():
        assert str(p.page_status) in ("200", "404")
        record = p.station
        links = []
        if str(p.page_status) == "200":
            file = PAGES / (record + ".html")
            assert digest(file) == p.sha256
            raw = file.read_text(encoding="utf8", errors="replace")
            links = station_links(raw)
            listed = set(p.station_doi.split(" | ")) - {""}
            if set(links) != listed:
                print("Check station metadata", record, listed, links, flush=True)
                raise ValueError(record)
        else:
            assert not p.station_doi and not p.sha256
        used = inventory[(inventory.station == record) & (inventory.status == 200)]
        checked.append(
            dict(
                station=record,
                source_lists=ids[record],
                downloaded_years=used.year.nunique(),
                page_status=p.page_status,
                station_doi=" | ".join(links),
                ngl_source=p.ngl_source,
                attribution=f"https://geodesy.unr.edu/NGLStationPages/attributions/{record}.atr2",
                sha256=p.sha256,
            )
        )
    pages = pd.DataFrame(checked)
    used = inventory[inventory.status == 200]
    unique = used.drop_duplicates(["station", "year", "sha256"])
    grouped = unique.groupby(["station", "year"]).size()
    counts = (
        inventory.groupby(["panel", "source", "group", "status"])
        .agg(
            station_years=("station", "size"),
            num_sites=("station", "nunique"),
            bytes=("bytes", "sum"),
            start=("year", "min"),
            end=("year", "max"),
        )
        .reset_index()
    )
    print(counts.to_string(index=False))
    data = dict(
        original={
            q.relative_to(BASE).as_posix(): digest(q)
            for li in ledgers().values()
            for q in li
        },
        scripts={
            q.name: digest(q)
            for q in (H / "attribution.py", Z / "catalog.py", Z / "attributions.py")
        },
        pages=table(Z / "station_sources.csv", pages),
        products=table(Z / "archive_summary.csv", counts),
        station_ids=len(pages),
        successful_sites=used.station.nunique(),
        retrieved_pages=int((pages.page_status.astype(str) == "200").sum()),
        sites_with_doi=int((pages.station_doi != "").sum()),
        distinct_station_dois=len(
            set(pages.station_doi.str.split(" | ", regex=False).explode()) - {""}
        ),
        requests_including_reuse=len(inventory),
        retrieved_including_reuse=len(used),
        successful_distinct_station_years=len(grouped),
        multiple_versions=int((grouped > 1).sum()),
        distinct_versions=len(unique),
        compressed_bytes=int(unique.bytes.sum()),
        substituted_measurements=False,
    )
    print({k: v for k, v in data.items() if isinstance(v, int)})
    write(Z / "product_inventory.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("harvest", "inventory"))
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    if a.action == "harvest":
        harvest(a.workers)
    else:
        provenance()
