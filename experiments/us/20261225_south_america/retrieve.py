"""Retrieve opaque archives in separate role directories. Do not decode them here."""

from concurrent.futures import ThreadPoolExecutor
from south import *
import fetch_queries as client


def archive_dir(role):
    assert role in ROLES
    return HOME / ("reference_zips" if role == "reference" else "sealed_zips")


def download(role):
    require_open()
    client.ARCHIVES = archive_dir(role)
    client.PAGES = HOME / "credit"
    jobs = []
    for reg in SECTORS:
        for station in names(reg, role).station:
            jobs.extend(
                (station, k)
                for k in (
                    [2024, 2025, 2026, 0] if role == "reference" else [2025, 2026, 0]
                )
            )
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(lambda p: client.retrieve(*p), jobs)):
            records.append(result)
            if (i + 1) % 25 == 0:
                print(role, i + 1, len(jobs), flush=True)
    df = pd.DataFrame(records)
    assert not df.duplicated(["year", "station"]).any()
    df = df.sort_values(["station", "year"]).reset_index(drop=True)
    links = df[df.year == 0][["station", "source", "status", "sha256", "doi"]].copy()
    links["credit"] = links.station.map(
        lambda name: f"{client.HOST}/NGLStationPages/attributions/{name}.atr2"
    )
    log = df[df.year > 0][
        ["station", "year", "source", "status", "bytes", "sha256", "utc"]
    ].copy()
    table(SA / f"{role}_credits.csv", links)
    table(SA / f"{role}_transport.csv", log)
    print(df.groupby(["year", "status"]).size(), flush=True)


if __name__ == "__main__":
    for name in ROLES:
        download(name)
