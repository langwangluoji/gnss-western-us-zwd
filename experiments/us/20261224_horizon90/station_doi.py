"""Build or check the station-page DOI ledger from NGL public metadata."""

import re
import time

import pandas as pd
import requests
from acquire import listing
from daily import OUT, sha

DIR = OUT / "station_pages"
TABLE = DIR / "citations.csv"


def read(site, old):
    url = f"https://geodesy.unr.edu/NGLStationPages/stations/{site}.sta"
    p = DIR / (site + ".html")
    if not p.exists():
        if site in old and old[site].page_status == 404:
            return [site, 404, "", url, ""]
        time.sleep(0.6)
        with requests.get(url, timeout=(15, 80)) as r:
            if r.status_code == 404:
                return [site, 404, "", url, ""]
            r.raise_for_status()
            if not r.content:
                raise ValueError("Missing station metadata")
            p.write_bytes(r.content)
    html = p.read_text(encoding="utf8", errors="replace")
    codes = " | ".join(sorted(set(re.findall(r"10\.7283/[A-Za-z0-9_-]+", html))))
    return [site, 200, codes, url, sha(p)]


def main():
    DIR.mkdir(exist_ok=True, parents=True)
    old = {}
    if TABLE.exists():
        stored = pd.read_csv(TABLE).fillna("")
        old = {v.station: v for v in stored.itertuples()}
    ids = sorted(
        set().union(*(listing(key)[0] for key in ("references", "sealed", "transfer")))
    )
    result = pd.DataFrame(
        [read(k, old) for k in ids],
        columns=["station", "page_status", "station_doi", "ngl_source", "sha256"],
    )
    if old:
        pd.testing.assert_frame_equal(
            stored.sort_values("station").reset_index(drop=True), result
        )
    else:
        result.to_csv(TABLE, index=False)
    print(
        len(result), int((result.station_doi != "").sum()), "stations with station DOI"
    )


if __name__ == "__main__":
    main()
