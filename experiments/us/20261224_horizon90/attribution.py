"""Recover original network data citations advertised on NGL station pages."""

import csv
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from acquire import listing
from daily import OUT, sha

PATH = OUT / "station_pages"
URL = "https://geodesy.unr.edu/NGLStationPages/stations/{s}.sta"


def get(s):
    path = PATH / (s + ".html")
    url = URL.format(s=s)
    if not path.exists():
        for i in range(3):
            try:
                time.sleep(1.0)
                r = requests.get(url, timeout=(15, 40))
                if r.status_code == 404:
                    return [s, 404, "", url, ""]
                if r.status_code in (429, 503):
                    time.sleep(45 + 60 * i)
                r.raise_for_status()
                if "Nevada Geodetic Laboratory" not in r.text:
                    raise ValueError("unexpected page")
                path.write_bytes(r.content)
                break
            except (requests.RequestException, ValueError):
                if i == 2:
                    return [s, "retry", "", url, ""]
                time.sleep(5 + 8 * i)
    raw = html.unescape(path.read_text(encoding="utf-8", errors="replace"))
    dois = sorted(
        set(
            re.findall(
                r'href\s*=\s*["\']https?://(?:dx\.)?doi\.org/(10\.[^"\'<> ]+)',
                raw,
                re.I,
            )
        )
    )
    dois = [d for d in dois if d.lower() != "10.1029/2018eo104623"]
    return [s, 200, " | ".join(dois), url, sha(path)]


if __name__ == "__main__":
    PATH.mkdir(exist_ok=True, parents=True)
    ids = sorted(
        set(s for k in ["references", "sealed", "transfer"] for s in listing(k)[0])
    )
    with (
        ThreadPoolExecutor(1) as pool,
        (PATH / "citations.csv").open("w", newline="", encoding="utf8") as g,
    ):
        w = csv.writer(g)
        w.writerow(["station", "page_status", "station_doi", "ngl_source", "sha256"])
        n = 0
        for i, row in enumerate(pool.map(get, ids), 1):
            w.writerow(row)
            g.flush()
            n += int(bool(row[2]))
            if i % 25 == 0 or i == len(ids):
                print(i, n, flush=True)
