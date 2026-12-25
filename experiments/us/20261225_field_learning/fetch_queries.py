"""Cache compressed NGL downloads without expanding any station-day records."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests
from domain import HERE, STORE, digest, frame, table, immutable, read, dump

HOST = "https://geodesy.unr.edu"
ARCHIVES = STORE / "unopened"
PAGES = STORE / "station_pages"


def retrieve(site, year):
    if not re.fullmatch("[A-Z0-9]{4}", site):
        raise ValueError(site)
    page = year == 0
    url = (
        f"{HOST}/NGLStationPages/stations/{site}.sta"
        if page
        else f"{HOST}/gps_timeseries/IGS20/trop/{site}/{site}.{year}.trop.zip"
    )
    path = (PAGES if page else ARCHIVES) / url.split("/")[-1]
    mark = path.with_name(path.name + ".json")
    if mark.exists():
        rec = read(mark)
        assert rec["source"] == url
        if rec["status"] == 200:
            assert digest(path) == rec["sha256"]
        return rec
    for i in range(5):
        try:
            time.sleep(0.35 * (2**i))
            with requests.get(
                url,
                timeout=(15, 80),
                headers={
                    "User-Agent": "GNSS-ZWD-research/1.0 (station transfer study)"
                },
            ) as r:
                status = r.status_code
                if status == 404:
                    record = dict(status=status, bytes=0, sha256="")
                else:
                    r.raise_for_status()
                    content = r.content
                    if (
                        status != 200
                        or not content
                        or (not page and content[:2] != b"PK")
                    ):
                        raise ValueError("unexpected response")
                    immutable(path, content)
                    record = dict(
                        status=status, bytes=len(content), sha256=digest(path)
                    )
                    if page:
                        record["doi"] = " | ".join(
                            sorted(
                                set(
                                    re.findall(
                                        r"10\.7283/[a-zA-Z0-9_-]+",
                                        content.decode("utf8", "replace"),
                                    )
                                )
                            )
                        )
            record.update(
                station=site,
                year=year,
                source=url,
                utc=datetime.now(timezone.utc).isoformat(),
            )
            dump(mark, record)
            return record
        except (requests.RequestException, ValueError):
            if i >= 4:
                raise


def fetch(site):
    return [retrieve(site, year) for year in (2025, 2026, 0)]


if __name__ == "__main__":
    _, q = frame()
    rows = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for task in workers.map(fetch, q.station):
            rows.extend(task)
            if len(rows) % 30 == 0:
                print(len(rows) // 3, "of", len(q), flush=True)
    df = pd.DataFrame(rows)
    assert not df.duplicated(["station", "year"]).any()
    df = df.sort_values(["station", "year"]).reset_index(drop=True)
    table(
        HERE / "query_files.csv",
        df[df.year > 0][
            ["station", "year", "source", "status", "bytes", "sha256", "utc"]
        ],
    )
    pages = df[df.year == 0][["station", "source", "status", "sha256", "doi"]].copy()
    pages["credit"] = pages.station.map(
        lambda s: f"{HOST}/NGLStationPages/attributions/{s}.atr2"
    )
    table(HERE / "query_credits.csv", pages)
    print(df.groupby(["year", "status"]).size())
