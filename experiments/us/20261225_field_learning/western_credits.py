"""Station-specific identifiers for the western hourly and ancillary daily networks.

Uses the two local station-page snapshots and public DOI metadata. Does not
open any GNSS or radiosonde observation archive. No contact fields are retained.
"""

import argparse
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests

from domain import HIST, HERE, H, STORE, US, digest, dump, frame, read, table

META = STORE / "citation_metadata"
CACHE = HIST / "sources/station_doi"
PREFIX = HERE / "western_sources"
LEGACY = US / "20261225_forecast_evidence/station_sources.csv"


def links(raw):
    labels = r"DOI\s+link\s+for\s+this\s+station"
    pattern = r'https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s<>"\']+)'
    return sorted(
        {
            doi
            for line in html.unescape(raw).splitlines()
            if re.search(labels, line, re.I)
            for doi in re.findall(pattern, line, re.I)
        }
    )


def station_pages():
    def df(p):
        return pd.read_csv(p, dtype=str, keep_default_na=False)

    ref, query = frame()
    daily = df(H / "spatial_sites.csv")
    query_pages = df(HERE / "query_credits.csv")
    previous = df(LEGACY)
    rows = []
    for label, cohort in (
        ("reference", ref),
        ("hourly_query", query),
        ("daily_query", daily),
    ):
        assert cohort.station.is_unique
        new = label == "hourly_query"
        records = (query_pages if new else previous).set_index(
            "station", verify_integrity=True
        )
        for name in sorted(cohort.station):
            row = records.loc[name]
            if new:
                f = STORE / "station_pages" / f"{name}.sta"
                page, link = row.source, row.credit
                status, dois = row.status, row.doi
            else:
                f = HIST / "station_pages" / f"{name}.html"
                page, link = row.ngl_source, row.attribution
                status, dois = row.page_status, row.station_doi
            assert page.endswith(f"/{name}.sta")
            assert link.endswith(f"/{name}.atr2")
            if status == "200":
                assert row.sha256 == digest(f)
                parsed = links(f.read_text(encoding="utf8", errors="replace"))
                assert set(parsed) == set(dois.split(" | ")) - {""}
            else:
                assert status == "404" and not dois and not row.sha256
                parsed = []
            rows.append(
                dict(
                    role=label,
                    station=name,
                    page=page,
                    status=int(status),
                    attribution=link,
                    doi_count=len(parsed),
                    identifiers=" | ".join(parsed),
                    page_sha256=row.sha256,
                )
            )
    out = pd.DataFrame(rows)
    assert out.station.is_unique and len(out) == 432
    return out


def get(doi):
    basename = doi.lower().replace("/", "_") + ".json"
    assert re.fullmatch(r"10\.\d+_[a-z0-9._-]+\.json", basename)
    p = CACHE / basename
    if not p.exists():
        p = META / basename
    if not p.exists():
        for attempt in range(3):
            time.sleep(0.6 + 2.0 * attempt)
            try:
                r = requests.get(
                    "https://api.datacite.org/dois/" + doi, timeout=(12, 30)
                )
                r.raise_for_status()
                a = r.json()["data"]["attributes"]
                assert a["doi"].lower() == doi.lower()
                packet = {
                    key: a.get(key)
                    for key in (
                        "doi",
                        "titles",
                        "publicationYear",
                        "publisher",
                        "types",
                        "updated",
                        "url",
                    )
                }
                packet["creators"] = [
                    {k: c.get(k) for k in ("familyName", "givenName", "name")}
                    for c in a["creators"]
                ]
                dump(p, packet)
                break
            except (requests.exceptions.RequestException, ValueError):
                if attempt == 2:
                    print("Metadata lookup incomplete", doi, flush=True)
                    return None
    a = read(p)
    assert a["doi"].lower() == doi.lower()

    def author(v):
        return v.get("name") or ", ".join(
            k for k in [v.get("familyName"), v.get("givenName")] if k
        )

    title = a["titles"][0]["title"]
    authors = " | ".join(author(v) for v in a["creators"])
    assert title and authors
    return dict(
        doi=doi,
        identifier="https://doi.org/" + doi,
        creators=authors,
        title=title,
        year=a["publicationYear"],
        publisher=a["publisher"],
        updated=a["updated"],
        metadata_sha256=digest(p),
    )


def build(download=False):
    sites = station_pages()
    summary = (
        sites.assign(listed=sites.doi_count > 0)
        .groupby("role")
        .agg(
            pages=("station", "size"),
            listed=("listed", "sum"),
            links=("doi_count", "sum"),
        )
    )
    print(summary, flush=True)
    if not download:
        return sites
    META.mkdir(parents=True, exist_ok=True)
    codes = sorted(set(d for s in sites.identifiers for d in s.split(" | ") if d))
    assert len(codes) == len({s.lower() for s in codes})
    print("Unique DOIs", len(codes), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        items = list(pool.map(get, codes))
    if any(k is None for k in items):
        raise RuntimeError("Could not verify all DOI records")
    meta = pd.DataFrame(items)
    assert set(meta.doi) == set(codes)
    table(PREFIX / "stations.csv", sites)
    table(PREFIX / "citations.csv", meta)
    dump(
        PREFIX / "summary.json",
        dict(
            provenance="NGL station-page citations. All data identifiers explicitly tagged by NGL are retained. A missing DOI does not imply an absence of attribution requirements. The station links are separate from citations to the processing centre.",
            roles=summary.to_dict("index"),
            status404=sites.loc[sites.status == 404, "station"].tolist(),
            doi=len(meta),
            sources={
                p.name: digest(p)
                for p in (
                    LEGACY,
                    HERE / "query_credits.csv",
                    H / "spatial_sites.csv",
                    HERE / "queries.csv",
                    PREFIX / "stations.csv",
                    PREFIX / "citations.csv",
                )
            },
        ),
    )
    return sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", action="store_true")
    build(parser.parse_args().metadata)
