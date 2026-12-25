"""Fetch public DataCite bibliographic metadata, retaining no contacts in the table."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import requests
import pandas as pd
from joined_sources import DEST, A, table, read, digest, write

CACHE = A / "sources" / "station_doi"


def path(doi):
    return CACHE / (doi.lower().replace("/", "_") + ".json")


def get(doi):
    q = path(doi)
    if q.exists():
        return 200
    for attempt in range(3):
        try:
            time.sleep(1 + attempt)
            result = requests.get(
                "https://api.datacite.org/dois/" + doi, timeout=(8, 30)
            )
            if result.status_code == 404:
                return 404
            if result.status_code == 429:
                time.sleep(60)
                continue
            result.raise_for_status()
            j = result.json()["data"]["attributes"]
            if j["doi"].lower() != doi.lower():
                raise ValueError("unexpected DOI")
            keep = {
                k: j.get(k)
                for k in [
                    "doi",
                    "titles",
                    "publisher",
                    "publicationYear",
                    "types",
                    "updated",
                ]
            }
            keep["creators"] = [
                {k: c.get(k) for k in ("name", "givenName", "familyName")}
                for c in j["creators"]
            ]
            write(q, keep)
            return 200
        except (requests.RequestException, ValueError, KeyError) as e:
            if attempt == 2:
                print(doi, type(e).__name__, flush=True)
            time.sleep(3 + attempt)
    return 0


def author(item):
    return (
        item.get("name")
        or ", ".join(
            str(s) for s in [item.get("familyName"), item.get("givenName")] if s
        )
    ).strip()


def clean(s):
    return " ".join(str(s).split())


def collect(pages):
    out = []
    for row in pages.itertuples():
        q = path(row.doi)
        record = dict(doi=row.doi, sites=row.downloaded, listed=row.listed)
        if q.exists():
            a = json.loads(q.read_bytes())
            assert a["doi"].lower() == row.doi.lower()
            names = list(filter(None, [author(k) for k in a["creators"]]))
            ttl = [
                k["title"]
                for k in a["titles"]
                if k.get("titleType") in [None, "Subtitle"]
            ]
            record.update(
                creators=clean(" | ".join(names)),
                year=a["publicationYear"],
                title=clean(". ".join(ttl)),
                publisher=clean(a["publisher"]),
                kind=a["types"]["resourceTypeGeneral"],
                metadata_updated=a["updated"],
                selection_sha256=digest(q),
            )
        out.append(record)
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["cache", "check", "save"])
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    a = parser.parse_args()
    pages = read(DEST / "attribution.csv")
    assert pages.doi.str.lower().is_unique
    if a.step == "cache":
        CACHE.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(a.workers) as pool:
            for i, (doi, r) in enumerate(zip(pages.doi, pool.map(get, pages.doi)), 1):
                if i % 20 == 0 or r != 200:
                    print(i, doi, r, flush=True)
    t = collect(pages)
    print(len(t), t.count().to_dict())
    if "title" in t:
        warn = t[t.title.fillna("").eq("") | t.creators.fillna("").eq("")]
        print("missing", len(warn), warn.doi.tolist()[:10])
        if a.step == "save":
            assert len(warn) == 0
            print(table(DEST / "credits.csv", t))
