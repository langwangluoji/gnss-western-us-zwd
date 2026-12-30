"""Inventory and retrospective coverage, without opening 2019 product files."""

import argparse
import calendar
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "artifacts/field_memory/air"
OUT = HERE / "air"
NOAA = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/"
EPA = "https://aqs.epa.gov/aqsweb/airdata/"
YEARS = (2016, 2017, 2018)
WEST = dict(
    zip(
        "AZ CA CO ID MT NV NM OR UT WA WY".split(),
        "04 06 08 16 30 32 35 41 49 53 56".split(),
    )
)


def require_year(y):
    if y not in YEARS:
        raise ValueError("Only 2016–2018 can be processed")


def source_files(y):
    require_year(y)
    return [(EPA + f"hourly_44201_{y}.zip", f"hourly_44201_{y}.zip")] + [
        (NOAA + str(y) + "/" + n, n) for n in noaa_list(y)
    ]


def noaa_list(y):
    files = re.findall(
        r'href="(CRNH0203-' + str(y) + r'-[A-Z]{2}_[\w.\-]+\.txt)"',
        (RAW / f"index_{y}.html").read_text(encoding="utf8"),
    )
    return sorted({n for n in files if n.split("-")[2][:2] in WEST})


def get(item):
    url, name = item
    dest = RAW / name
    if dest.exists():
        return
    tmp = RAW / (name + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(15, 100), stream=True) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(512 * 1024):
                        f.write(chunk)
            if name.endswith(".zip") and not zipfile.is_zipfile(tmp):
                raise ValueError("Invalid ZIP")
            tmp.replace(dest)
            return
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise


def catalog(fetch):
    RAW.mkdir(parents=True, exist_ok=True)
    files = [(NOAA + str(y) + "/", f"index_{y}.html") for y in (*YEARS, 2019)]
    files += [
        (NOAA + "README.txt", "README.txt"),
        (EPA + "download_files.html", "download_files.html"),
    ]
    if fetch:
        for item in files:
            get(item)
    listing = (RAW / "download_files.html").read_text(encoding="utf8")
    for y in (*YEARS, 2019):
        if not noaa_list(y) or f'href="hourly_44201_{y}.zip"' not in listing:
            raise ValueError(f"Missing catalog entries for {y}")
    products = [x for y in YEARS for x in source_files(y)]
    if fetch:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, products))
    for url, name in files + products:
        path = RAW / name
        with path.open("rb") as f:
            yield dict(
                file=name,
                url=url,
                bytes=path.stat().st_size,
                sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            )


def bounds(y):
    require_year(y)
    return (366 if calendar.isleap(y) else 365) * 24 - 1


def crn(y, dropped):
    require_year(y)
    for name in noaa_list(y):
        # NOAA year includes next January 1, 00:00. Remove before parsing values.
        data = (RAW / name).read_bytes().splitlines()
        kept = []
        for r in data:
            if r[6:10] == str(y).encode() and r[6:19] != f"{y}0101 0000".encode():
                kept.append(r)
            else:
                dropped[r[6:19].decode()] += 1
        df = pd.read_csv(
            io.BytesIO(b"\n".join(kept)),
            sep=r"\s+",
            header=None,
            usecols=[0, 1, 2, 5, 6, 7, 9],
            dtype=str,
            keep_default_na=False,
        )
        df.columns = ["site", "date", "clock", "version", "lon", "lat", "value"]
        df["end"] = pd.to_datetime(df.date + df.clock, format="%Y%m%d%H%M")
        df["poc"] = "aggregate"
        df["valid"] = df.value.astype(float).gt(-9999)
        yield df


def epa_batches(f, y, dropped):
    # AQS archives are organised by local date. Strip observations crossing the
    # UTC cut using only the first 13 fields. Never use the date of revision.
    require_year(y)
    first = f.readline()
    if next(csv.reader([first.decode()]))[11:14] != [
        "Date GMT",
        "Time GMT",
        "Sample Measurement",
    ]:
        raise ValueError("Unexpected EPA time schema")
    states = tuple(f'"{s}",'.encode() for s in WEST.values())
    start, stop = f'"{y}-01-01","00:00"'.encode(), f'"{y}-12-31","23:00"'.encode()
    while chunk := f.read(16 * 1024**2):
        if not chunk.endswith(b"\n"):
            chunk += f.readline()
        kept = []
        for line in chunk.splitlines():
            if line.startswith(states):
                prefix = line.split(b",", 13)
                stamp = b",".join(prefix[11:13])
                if len(stamp) != len(start):
                    raise ValueError("Unexpected UTC timestamp")
                if not start <= stamp < stop:
                    dropped[stamp.decode()] += 1
                    continue
                kept.append(line)
        if kept:
            yield io.BytesIO(first + b"\n".join(kept))


def ozone(y, dropped):
    require_year(y)
    name = f"hourly_44201_{y}"
    with zipfile.ZipFile(RAW / (name + ".zip")) as z, z.open(name + ".csv") as f:
        for buf in epa_batches(f, y, dropped):
            df = pd.read_csv(
                buf,
                dtype=str,
                keep_default_na=False,
                encoding="latin1",
                usecols=[0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 17, 19],
            )
            df.columns = [
                "state",
                "county",
                "code",
                "parameter",
                "poc",
                "lat",
                "lon",
                "datum",
                "date",
                "clock",
                "value",
                "unit",
                "qualifier",
                "version",
            ]
            if not (df.parameter.eq("44201") & df.unit.eq("Parts per million")).all():
                raise ValueError("Check O3 units or parameter")
            df["site"] = df.state + "-" + df.county + "-" + df.code
            df["end"] = pd.to_datetime(
                df.date + df.clock, format="%Y-%m-%d%H:%M"
            ) + pd.Timedelta(hours=1)
            df["valid"] = np.isfinite(
                pd.to_numeric(df.value, errors="coerce")
            ) & df.qualifier.eq("")
            yield df


def summarize(kind, y):
    dropped, methods, flags, datums = Counter(), Counter(), Counter(), Counter()
    sites, pcs, points = {}, {}, {}
    n = bounds(y)
    origin = pd.Timestamp(y, 1, 1)
    seen = valid = duplicate = 0
    for df in (crn if kind == "temperature" else ozone)(y, dropped):
        if not df.end.dt.minute.eq(0).all():
            raise ValueError("Unexpected time resolution")
        df["i"] = ((df.end - origin) / pd.Timedelta(hours=1)).astype(int) - 1
        if not df.i.between(0, n - 1).all():
            raise ValueError("Out-of-window UTC hour")
        methods.update(df.version.value_counts().to_dict())
        if kind == "ozone":
            flags.update(df.qualifier.value_counts().to_dict())
            datums.update(df.datum.value_counts().to_dict())
        seen += len(df)
        valid += int(df.valid.sum())
        for site, group in df.groupby("site", sort=False):
            points.setdefault(site, set()).update(
                zip(group.lat.astype(float), group.lon.astype(float))
            )
            sites.setdefault(site, np.zeros(n, dtype=np.uint8))
            for poc, rows in group.groupby("poc"):
                mask = pcs.setdefault((site, poc), np.zeros(n, dtype=bool))
                ix = rows.i[rows.valid].values
                duplicate += len(ix) - int((~mask[np.unique(ix)]).sum())
                mask[ix] = True
    for (s, _), mask in pcs.items():
        sites[s] += mask
    if not seen:
        raise ValueError("No records")
    out = []
    for s, counts in sorted(sites.items()):
        ok = counts > 0
        windows = np.convolve(
            ok.astype(np.int16), np.ones(337, dtype=np.int16), "valid"
        )
        out.append(
            dict(
                domain=kind,
                year=y,
                site=s,
                coordinates=len(points[s]),
                lat=min(points[s])[0],
                lon=min(points[s])[1],
                position_set="|".join(f"{lat},{lon}" for lat, lon in sorted(points[s])),
                monitors=sum(x == s for x, _ in pcs),
                valid_hours=int(ok.sum()),
                denominator=n,
                complete_337=int((windows == 337).sum()),
                overlapping_hours=int((counts > 1).sum()),
            )
        )
    hits = np.stack(list(sites.values())) > 0
    total = hits.size
    return out, dict(
        domain=kind,
        year=y,
        rows=seen,
        valid_rows=valid,
        excluded_endpoints=sum(dropped.values()),
        excluded_source_timestamps=dict(dropped),
        monitors=len(pcs),
        repeated_monitor_hours=duplicate,
        distinct_sites=len(sites),
        active_sites=int(hits.any(axis=1).sum()),
        site_hours=int(hits.sum()),
        possible=total,
        missing_rate=round(1 - hits.mean().item(), 6),
        sites_over_80pct=int((hits.mean(axis=1) >= 0.8).sum()),
        overlapping_hours=sum(x["overlapping_hours"] for x in out),
        complete_337=sum(x["complete_337"] for x in out),
        median_active_sites=float(np.median(hits.sum(axis=0))),
        method_or_version=dict(methods),
        qualifiers=dict(flags),
        datums=dict(datums),
    )


def location_screen(rows):
    """A conservative review list, not a station split or identity assertion."""
    points = {}
    for row in rows:
        for position in row["position_set"].split("|"):
            points.setdefault(row["site"], set()).add(
                tuple(map(float, position.split(",")))
            )
    loc = [(s, lat, lon) for s in sorted(points) for lat, lon in sorted(points[s])]
    rad = np.radians(np.array([r[1:] for r in loc]))
    lat, lon = rad.T
    a = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    km = np.arcsin(np.sqrt(a.clip(0, 1))) * 12742
    # Always connect multiple coordinates under one identifier. Record any cross-code pair.
    pairs = set()
    for i, j in zip(*np.where(np.triu(km <= 1.0, 1))):
        if loc[i][0] != loc[j][0]:
            pairs.add((loc[i][0], loc[j][0]))
    roots = {s: s for s in points}

    def root(s):
        while s != roots[s]:
            s = roots[s]
        return s

    for s, t in sorted(pairs):
        roots[max(root(s), root(t))] = min(root(s), root(t))
    for row in rows:
        row["review_group"] = root(row["site"])
    return dict(
        site_ids=len(roots),
        location_components=len({root(s) for s in roots}),
        multiple_positions=sorted(s for s, coords in points.items() if len(coords) > 1),
        cross_code_pairs_within_1km=sorted(pairs),
    )


def cache_year(job):
    """One development matrix per archive. A smaller POC is a tie-break only."""
    kind, y = job
    n = bounds(y)
    groups = {}
    for df in (crn if kind == "temperature" else ozone)(y, Counter()):
        df["i"] = ((df.end - pd.Timestamp(y, 1, 1)) / pd.Timedelta(hours=1)).astype(
            int
        ) - 1
        if not df.i.between(0, n - 1).all() or not df.end.dt.minute.eq(0).all():
            raise ValueError("Out-of-window UTC hour")
        for key, rows in df.groupby(["site", "lat", "lon", "poc"], sort=False):
            site, lat, lon, poc = key
            ident = (site, float(lat), float(lon))
            vals, ids = groups.setdefault(
                ident, (np.full(n, np.nan, np.float32), np.full(n, 32767, np.int16))
            )
            ok = rows[rows.valid]
            idx = ok.i.to_numpy()
            pid = 0 if kind == "temperature" else int(poc)
            if len(np.unique(idx)) != len(idx) or (ids[idx] == pid).any():
                raise ValueError("Repeated event within monitor")
            use = pid < ids[idx]
            vals[idx[use]] = ok.value.to_numpy(dtype=np.float32)[use]
            ids[idx[use]] = pid
    keys = sorted(groups)
    v = np.stack([groups[k][0] for k in keys], axis=1)
    h = np.datetime64(f"{y}-01-01T01", "h") + np.arange(n)
    loc = RAW / f"{kind}_{y}.npz"
    np.savez_compressed(
        loc,
        end_utc=h,
        value=v,
        poc=np.stack([groups[k][1] for k in keys], axis=1),
        site=np.array([k[0] for k in keys]),
        lat=np.array([k[1] for k in keys]),
        lon=np.array([k[2] for k in keys]),
        unit="degC" if kind == "temperature" else "ppm",
    )
    return loc.name, v.shape, int(np.isfinite(v).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()
    if args.cache_only:
        with ThreadPoolExecutor(2) as pool:
            for item in pool.map(
                cache_year, [(k, y) for k in ("temperature", "ozone") for y in YEARS]
            ):
                print(item, flush=True)
        return
    files = list(catalog(args.fetch))
    OUT.mkdir(exist_ok=True)
    stats, sites, screen = [], [], {}
    for domain in ("temperature", "ozone"):
        domain_rows = []
        for year in YEARS:
            rows, summary = summarize(domain, year)
            print(
                domain,
                year,
                summary["distinct_sites"],
                summary["site_hours"],
                flush=True,
            )
            stats.append(summary)
            domain_rows.extend(rows)
        screen[domain] = location_screen(domain_rows)
        sites.extend(domain_rows)
    pd.DataFrame(sites).to_csv(OUT / "coverage.csv", index=False, lineterminator="\n")
    pd.DataFrame(files).to_csv(OUT / "sources.csv", index=False, lineterminator="\n")
    report = {
        "western_states": WEST,
        "location_review": screen,
        "2019_metadata_only": {
            "noaa_names": noaa_list(2019),
            "epa_name": "hourly_44201_2019.zip",
        },
        "stats": stats,
    }
    (OUT / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
