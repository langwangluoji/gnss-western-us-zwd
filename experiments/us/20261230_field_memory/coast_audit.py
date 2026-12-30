"""NOAA verified hourly-height audit. Only the 2016-2018 labels may be fetched."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIVATE = HERE.parents[2] / "artifacts/field_memory/coast"
PUBLIC = HERE / "coast"
MD = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"
DATA = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
YEARS = (2016, 2017, 2018)
INVENTORY = "Verified Hourly Height Water Level"
BOX = (-77.25, 36.75, -75.72, 39.65)
ZIP = "gshhg-shp-2.3.7.zip"
SHORE = f"https://github.com/GenericMappingTools/gshhg-gmt/releases/download/2.3.7/{ZIP}"


def labels_url(site, year):
    if year not in YEARS or len(site) != 7 or not site.isdigit():
        raise ValueError("Outside the registered coastal label window or bad station ID")
    return (f"{DATA}?begin_date={year}0101&end_date={year}1231&station={site}"
            "&product=hourly_height&datum=NAVD&time_zone=gmt&units=metric"
            "&application=GNSS_Field_Memory_Audit&format=json")


def save_inputs(inputs):
    """One response per cache key. Limit the NOAA request rate and bound retries."""
    def get(item):
        name, url = item
        path = PRIVATE / name
        if path.exists():
            return
        path.parent.mkdir(exist_ok=True, parents=True)
        for wait in (1, 4, None):
            try:
                time.sleep(0.45)
                with urllib.request.urlopen(url, timeout=40) as response:
                    raw = response.read()
                if name.endswith(".xml"):
                    if ET.fromstring(raw).tag != "DataInventory":
                        raise ValueError("Unexpected inventory")
                elif name.endswith(".json"):
                    parsed = json.loads(raw)
                    if "error" in parsed:
                        raise ValueError(parsed["error"])
                elif not zipfile.is_zipfile(io.BytesIO(raw)):
                    raise ValueError("Incomplete shoreline archive")
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
                print("cached", name, len(raw), flush=True)
                return
            except Exception as exc:
                if wait is None:
                    print("failed", name, str(exc), flush=True)
                    return
                time.sleep(wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get, inputs.items()))


def navd(datum):
    return (datum.get("units") == "meters" and not datum.get("superseded")
            and datum.get("OrthometricDatum") == "NAVD88"
            and any(d["name"] == "NAVD88" and d.get("value") is not None
                    and np.isfinite(float(d["value"])) for d in datum.get("datums") or []))


def inventory_spans(raw, site):
    root = ET.fromstring(raw)
    if root.get("id") != site:
        raise ValueError("Inventory site mismatch")
    return [(p.attrib["first"], p.attrib["last"]) for p in root.iter("parameter")
            if p.attrib.get("name") == INVENTORY]


def overlaps(spans, year):
    return any(a < f"{year+1}-01-01 00:00" and b >= f"{year}-01-01 00:00" for a, b in spans)


def catalogue(fetch):
    urls = {"network.json": f"{MD}.json?type=waterlevels"}
    if fetch:
        save_inputs(urls)
    stations = json.loads((PRIVATE / "network.json").read_bytes())["stations"]
    west, south, east, north = BOX
    sites = sorted((s for s in stations if south < s["lat"] < north
                    and west < s["lng"] < east), key=lambda s: s["id"])
    for s in sites:
        i = s["id"]
        urls[f"meta/{i}.xml"] = f"{MD}/{i}/datainventory.xml"
        urls[f"meta/{i}.json"] = f"{MD}/{i}/datums.json?units=metric"
    if fetch:
        save_inputs(urls)
    rows = []
    for s in sites:
        i = s["id"]
        datum = json.loads((PRIVATE / f"meta/{i}.json").read_bytes())
        spans = inventory_spans((PRIVATE / f"meta/{i}.xml").read_bytes(), i)
        ok = navd(datum) and datum["epoch"] == "1983-2001"
        rows.append(dict(site=i, name=s["name"], lat=s["lat"], lon=s["lng"],
                         epoch=datum.get("epoch"), accepted=datum.get("accepted"),
                         navd88=int(navd(datum)), datum_ok=int(ok),
                         **{f"listed_{yr}": int(overlaps(spans, yr)) for yr in YEARS + (2019,)}))
        if ok:
            for yr in YEARS:
                if overlaps(spans, yr):
                    urls[f"height/{i}-{yr}.json"] = labels_url(i, yr)
    if fetch:
        save_inputs(urls)
    return rows, urls


def max_gap(good):
    """Longest edge-inclusive run of missing clock hours."""
    return int(np.diff(np.r_[-1, np.flatnonzero(good), len(good)]).max()-1)


def height(raw, site, year):
    labels_url(site, year)
    doc = json.loads(raw)
    if doc["metadata"]["id"] != site:
        raise ValueError("Wrong gauge")
    start = datetime(year, 1, 1)
    n = (datetime(year+1, 1, 1)-start).days * 24
    y = np.full(n, np.nan, np.float32)
    used = set()
    missing = inferred = limited = 0
    for row in doc["data"]:
        t = datetime.strptime(row["t"], "%Y-%m-%d %H:%M")
        if t.year != year or t.minute or t in used:
            raise ValueError(f"Duplicate, misaligned or out-of-year record {site} {t}")
        used.add(t)
        flags = row["f"].split(",")
        if len(flags) != 2 or set(flags) - {"0", "1"}:
            raise ValueError("Unknown hourly flags")
        if not row["v"] or not math.isfinite(float(row["v"])):
            missing += 1
        elif flags[0] == "1":
            inferred += 1
        elif flags[1] == "1":
            limited += 1
        else:
            y[int((t-start).total_seconds()/3600)] = float(row["v"])
    good = np.isfinite(y)
    stats = dict(site=site, year=year, expected=n, absent=n-len(used), empty=missing,
                 inferred=inferred, limit_only=limited, usable=int(good.sum()),
                 coverage=round(float(good.mean()), 6), gap_h=max_gap(good))
    return y, stats


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def connectivity(gauges):
    """Independent coastline audit. Water membership does not imply direct flow."""
    from pyproj import Transformer
    import shapefile
    import shapely as sh
    from shapely.ops import transform

    box = sh.box(-77.36, 36.67, -75.61, 39.71)
    with zipfile.ZipFile(PRIVATE / ZIP) as archive:
        buf = io.BytesIO(archive.read("GSHHS_shp/f/GSHHS_f_L1.shp"))
    with shapefile.Reader(shp=buf) as reader:
        polygons = []
        for rec in reader.iterShapes(bbox=box.bounds):
            if len(rec.parts) != 1:
                raise ValueError("Expected a single ring for each GSHHG L1 polygon")
            polygons.append(sh.clip_by_rect(sh.Polygon(rec.points), *box.bounds))
    land = sh.union_all(sh.make_valid(polygons))
    bay = next(poly for poly in sh.get_parts(box-land) if poly.contains(sh.Point(-76.25, 38.70)))
    project = Transformer.from_crs(4326, 32618, always_xy=True).transform
    bay_xy = transform(project, bay)
    xy = {}
    for row in gauges:
        point = sh.Point(*project(row["lon"], row["lat"]))
        dist = point.distance(bay_xy)
        row.update(offset_m=round(dist, 1), connected=int(dist <= 1000))
        if row["connected"]:
            xy[row["site"]] = point
    pairs = []
    for (i, a), (j, b) in itertools.combinations(xy.items(), 2):
        line = sh.LineString([a, b])
        middle = sh.LineString([line.interpolate(1000), line.interpolate(-1000)])
        outside = middle.difference(bay_xy).length
        pairs.append(dict(site1=i, site2=j, chord_km=round(line.length/1000, 4),
                          outside_m=round(outside, 1), barrier=int(outside >= 1000)))
    return pairs


def audit(rows, urls):
    gauges = [r for r in rows if r["datum_ok"] and all(r[f"listed_{y}"] for y in YEARS[:2])]
    for row in rows:
        row.update(offset_m="", connected=0)
    pairs = connectivity(gauges)
    member = np.array([bool(r["connected"]) for r in gauges])
    times = np.arange("2016-01-01", "2019-01-01", dtype="datetime64[h]")
    sites = np.array([r["site"] for r in gauges])
    counts, arrays, summaries = [], [], []
    for yr in YEARS:
        columns = []
        for i in sites:
            values, stats = height((PRIVATE / f"height/{i}-{yr}.json").read_bytes(), i, yr)
            counts.append(stats)
            columns.append(values)
        year = np.stack(columns, axis=1)
        arrays.append(year)
        for name, subset in [("datum", year), ("connected", year[:, member])]:
            good = np.isfinite(subset)
            active = good.sum(axis=1)
            summaries.append(dict(year=yr, role="train" if yr < 2018 else "development",
                                  network=name, sites=good.shape[1], hours=len(active), valid=int(active.sum()),
                                  complete_hours=int((active == good.shape[1]).sum()),
                                  min_active=int(active.min()), median_active=float(np.median(active)),
                                  sites_ge90=int((good.mean(axis=0)>=.90).sum())))
    matrix = np.concatenate(arrays)
    if matrix.shape != (len(times), len(sites)):
        raise ValueError("Grid mismatch")
    for name, keep in [("hourly", np.ones(len(gauges), bool)), ("connected", member)]:
        np.savez_compressed(PRIVATE/f"{name}.npz", values=matrix[:, keep], time=times, site=sites[keep],
                            lat=np.array([r["lat"] for r in gauges])[keep],
                            lon=np.array([r["lon"] for r in gauges])[keep])
    PUBLIC.mkdir(parents=True, exist_ok=True)
    table(PUBLIC/"catalogue.csv", rows)
    table(PUBLIC/"quality.csv", counts)
    table(PUBLIC/"coverage.csv", summaries)
    table(PUBLIC/"pairs.csv", pairs)
    table(PUBLIC/"sources.csv", [dict(file=name, url=url,
        sha256=hashlib.sha256((PRIVATE / name).read_bytes()).hexdigest()) for name, url in urls.items()])
    print(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rows, urls = catalogue(args.fetch)
    urls[ZIP] = SHORE
    if args.fetch:
        save_inputs({ZIP: SHORE})
    audit(rows, urls)
