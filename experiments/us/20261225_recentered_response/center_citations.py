"""Original data acknowledgements for the added station list."""

import pandas as pd
from center_frame import U, sites, digest, table
from attributions import PAGES, FIELDS, attribution, station_links


def run():
    sources = []
    PAGES.mkdir(exist_ok=True, parents=True)
    for i, s in enumerate(sorted(sites().station), 1):
        entry = attribution.get(s)
        status = entry[1]
        assert status in (200, 404), s
        if status == 200:
            p = PAGES / (s + ".html")
            assert digest(p) == entry[4]
            direct = station_links(p.read_text(encoding="utf8", errors="replace"))
            assert set(direct) == set(entry[2].split(" | ")) - {""}, s
        sources.append(entry)
        if i % 20 == 0:
            print(i, flush=True)
    t = pd.DataFrame(sources, columns=FIELDS)
    t["attribution"] = t.station.map(
        lambda s: f"https://geodesy.unr.edu/NGLStationPages/attributions/{s}.atr2"
    )
    print(len(t), int(t.station_doi.ne("").sum()), table(U / "citations.csv", t))


if __name__ == "__main__":
    run()
