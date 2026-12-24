"""Ingest nominal GNSS product days. Unseen series require a frozen prediction manifest."""

import argparse
import calendar
import csv
import gzip
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from acquire import NG, listing
from daily import (
    HERE,
    LAYOUTS,
    OUT,
    RECENT,
    collect,
    read_one,
    recent_means,
    sha,
    stations,
    timeidx,
)

FIRST = "20261210_0.2"
PACK = OUT / "series"
SEALED = ("sealed", "transfer", "cas_test")
ROOT_YEAR = 2008
REFERENCE = ("references", "prior")
DIAGNOSTICS = "present bad_coord bad_format valid_hours valid_samples available duplicate_epochs negative high".split()


def xyz(lat, lon, height):
    """WGS84 geodetic to Cartesian metres."""
    a = 6378137.0
    e2 = 0.0066943799901413165
    x = np.deg2rad(lon)
    t = np.deg2rad(lat)
    n = a / np.sqrt(1 - e2 * np.sin(t) ** 2)
    h = (n + height) * np.cos(t)
    return np.array([h * np.cos(x), h * np.sin(x), (n * (1 - e2) + height) * np.sin(t)])


def properties(role):
    if role in REFERENCE:
        q = stations("train").iloc[LAYOUTS[FIRST]].copy().reset_index(drop=True)
    elif role in ["sealed", "cas_test"]:
        q = stations("test")
    elif role == "transfer":
        q = pd.read_csv(HERE / "spatial_sites.csv")
    else:
        raise ValueError(role)
    assert q.station.is_unique
    return q


def read_ngl_file(buf, st, year, doy, pos):
    """Read only epoch, identifier, coordinates and the TRWET field."""
    text = gzip.decompress(buf)
    block = text.split(b"+TROP/STA_COORDINATES", 1)[1].split(
        b"-TROP/STA_COORDINATES", 1
    )[0]
    xyzrow = [line.split() for line in block.splitlines() if line.startswith(b" " + st)]
    if len(xyzrow) != 1:
        raise ValueError("coordinate count")
    xyzday = np.array(xyzrow[0][4:7], dtype=float)
    delta = np.linalg.norm(xyzday - pos)
    if not np.isfinite(delta):
        raise ValueError("coordinate")
    nodata = np.full(8, 0, dtype=np.int64)
    if delta > 100.0:
        nodata[0] = 1
        return np.nan, nodata, delta, np.full(24, np.nan)
    block = (
        text.split(b"+TROP/SOLUTION", 1)[1]
        .split(b"-TROP/SOLUTION", 1)[0]
        .strip(b"\r\n ")
    )
    head, body = block.split(b"\n", 1)
    fields = [v.strip(b"_*") for v in head.split()]
    if fields[:5] != [b"SITE", b"EPOCH", b"TROTOT", b"SIG", b"TRWET"]:
        raise ValueError("field header")
    prefix = st + b" " + f"{year % 100:02}:{doy:03}:".encode()
    rows = [r.split(maxsplit=5) for r in body.splitlines() if r.strip()]
    if not rows:
        raise ValueError("empty")
    # Verify the epoch prefix without parsing any of the ancillary observables.
    if any(k[0] != st or k[1][:-5] != prefix[5:] for k in rows):
        raise ValueError("epoch alignment")
    sec = np.fromiter((int(k[1][-5:]) for k in rows), dtype="i4")
    if np.any(sec % 300) or sec.max() >= 86400 or sec.min() < 0:
        raise ValueError("cadence")
    val = np.array([k[4] for k in rows], dtype="f8")
    negative = int((val < 0).sum())
    high = int((val > 700).sum())
    bad = (val < 0) | (val > 700) | ~np.isfinite(val)
    val[bad] = np.nan
    ix = sec // 300
    slots = np.full(288, np.nan)
    slots[ix] = val
    dup = len(ix) - len(np.unique(ix)) if (np.diff(ix) <= 0).any() else 0
    if dup:
        diff = ~np.isclose(slots[ix], val, atol=0, rtol=0, equal_nan=True)
        slots[ix[diff]] = np.nan
    hourly = slots.reshape(24, 12)
    nt = np.isfinite(hourly).sum(1)
    ok = nt >= 6
    nh = int(ok.sum())
    profile = np.where(ok, np.nansum(hourly, axis=1) / np.maximum(nt, 1), np.nan)
    zwd = np.mean(profile[ok]) if nh >= 18 else np.nan
    return (
        zwd,
        [0, 0, nh, int(nt.sum()), int(nh >= 18), dup, negative, high],
        delta,
        profile,
    )


def ngl_one(args):
    role, sta, year, pos, path, expected = args
    size = 365 + int(calendar.isleap(year))
    days = np.full(size, np.nan, "f4")
    hourly = np.full((size, 24), np.nan, "f4")
    info = np.zeros((size, len(DIAGNOSTICS)), dtype="i4")
    out = {
        "role": role,
        "station": sta,
        "year": year,
        "archive": int(path is not None),
        "sha256": expected,
    }
    deltas = []
    errors = []
    if path is not None:
        if sha(path) != expected:
            raise RuntimeError(f"Archive digest changed {path.name}")
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                name = entry.filename.split(".")
                if entry.is_dir():
                    continue
                if name[:2] != [sta, str(year)] or name[3:] != ["trop", "gz"]:
                    raise ValueError(entry.filename)
                doy = int(name[2])
                if doy < 1 or doy > size or info[doy - 1, 0] != 0:
                    raise ValueError(entry.filename)
                info[doy - 1, 0] = 1
                try:
                    val, vals, dist, hh = read_ngl_file(
                        z.read(entry), sta.encode(), year, doy, pos
                    )
                    deltas.append(float(dist))
                    days[doy - 1] = val
                    hourly[doy - 1] = hh
                    info[doy - 1, 1:] = vals
                except (ValueError, IndexError, EOFError, gzip.BadGzipFile) as e:
                    info[doy - 1, 2] = 1
                    errors.append(f"{doy}: {type(e).__name__} {str(e)[:80]}")
    out.update({k: int(x) for k, x in zip(DIAGNOSTICS, info.sum(0))})
    out["max_coord_delta_m"] = round(max(deltas), 3) if deltas else None
    out["first_error"] = errors[0] if errors else ""
    # Daily sampling diagnostics for verification. Never exposed through state.source.
    pair = np.stack([hourly[:, [0, 12]].mean(1), hourly[:, [11, 23]].mean(1)], axis=-1)
    return days, info[:, 3].astype("u1"), out, recent_means(hourly), pair, hourly


def digest_list(role, allow_partial=False):
    fn = NG / ("additional.csv" if role in ("prior", "transfer") else "downloads.csv")
    table = {}
    with fn.open(encoding="utf8") as g:
        for r in csv.DictReader(g):
            if r["role"] == role:
                table[(r["site"], int(r["year"]))] = r
    if not allow_partial:
        names, years = listing(role)
        assert len(table) == len(names) * len(years)
        if any(r["status"] not in ("200", "404") for r in table.values()):
            raise RuntimeError("Unresolved downloads, retry acquisition")
    return table


def destinations(role):
    return PACK / (role + ".npz"), PACK / (role + "_input.csv")


def assemble_ngl(role, workers=4):
    if role in SEALED:
        from freeze import require_seal

        require_seal()
    table = digest_list(role)
    names, years = listing(role)
    meta = properties(role)
    assert meta.station.tolist() == names
    n = len(names)
    start = timeidx(f"{years[0]}-01-01")
    end = timeidx(f"{years[-1] + 1}-01-01")
    daily = np.full((end - start, n), np.nan, "f4")
    hours = np.zeros_like(daily, dtype="u1")
    recent = np.full((*daily.shape, len(RECENT)), np.nan, "f4")
    pair = np.full((*daily.shape, 2), np.nan, "f4")
    hourly = np.full((*daily.shape, 24), np.nan, "f4") if role != "prior" else None
    args = []
    for yr in years:
        for s in meta.itertuples():
            r = table[s.station, yr]
            path = (
                NG / role / f"{s.station}.{yr}.trop.zip"
                if r["status"] == "200"
                else None
            )
            args.append(
                (role, s.station, yr, xyz(s.lat, s.lon, s.height), path, r["sha256"])
            )
    timer = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (y, h, rec, hr, pairs, values) in enumerate(
            pool.map(ngl_one, args, chunksize=4)
        ):
            j = i % n
            offset = timeidx(f"{rec['year']}-01-01") - start
            assert names[j] == rec["station"]
            daily[offset : offset + len(y), j] = y
            hours[offset : offset + len(y), j] = h
            recent[offset : offset + len(y), j] = hr
            pair[offset : offset + len(y), j] = pairs
            if hourly is not None:
                hourly[offset : offset + len(y), j] = values
            rows.append(rec)
            if j == n - 1:
                print(
                    role,
                    rec["year"],
                    int(np.isfinite(daily[offset : offset + len(y)]).sum()),
                    round(time.monotonic() - timer, 1),
                    flush=True,
                )
    d = pd.DataFrame(rows)
    path, manifest = destinations(role)
    d.to_csv(manifest, index=False)
    print(d[DIAGNOSTICS].sum().to_dict(), flush=True)
    if d.bad_format.sum() > 0:
        print(
            d[d.bad_format > 0][["station", "year", "first_error"]]
            .head()
            .to_string(index=False),
            flush=True,
        )
    assert np.array_equal(hours >= 18, np.isfinite(daily))
    extra = {"recent": recent} if role in REFERENCE else {"two_samples": pair}
    if hourly is not None:
        assert np.array_equal(np.isfinite(hourly).sum(-1), hours)
        extra["hourly"] = hourly
    if role == "references" and path.exists():
        with np.load(path) as old:
            for name, arr in [("z", daily), ("recent", recent), ("count", hours)]:
                np.testing.assert_array_equal(old[name], arr)
            print("Original reference summaries verified", flush=True)
    np.savez(path, z=daily, count=hours, start=start, names=np.asarray(names), **extra)


def cas_hourly(workers):
    """Only predeclared references are opened for the subdaily features."""
    ix = sorted(set(sum(list(LAYOUTS.values()), [])))
    names = stations("train").iloc[ix].station.tolist()
    assert set(names).isdisjoint(stations("test").station)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = list(
            pool.map(read_one, [(i, 2000, 2021, "recent") for i in names], chunksize=3)
        )
    z = np.column_stack([e[0] for e in recs])
    recent = np.stack([e[-1] for e in recs], axis=1)
    old = np.load(OUT / "train.npz")
    j = pd.Index(old["names"]).get_indexer(names)
    assert (j >= 0).all()
    np.testing.assert_array_equal(old["z"][:, j], z[: len(old["z"])])
    tail = np.load(PACK / "cas_reference.npz")
    np.testing.assert_array_equal(tail["names"], names)
    np.testing.assert_array_equal(tail["z"], z[int(tail["start"]) :])
    path, manifest = destinations("cas_hourly")
    pd.DataFrame([e[2] for e in recs]).to_csv(manifest, index=False)
    np.savez(path, z=z, recent=recent, names=np.asarray(names), start=0)
    print("reference-hour verification passed", z.shape, recent.shape, flush=True)


def assemble_cas(role, workers=4):
    if role == "cas_test":
        from freeze import require_seal

        require_seal()
        names = stations("test").station.tolist()
        lo = 2021
    else:
        assert role == "cas_reference"
        ix = sorted(set(sum(list(LAYOUTS.values()), [])))
        names = stations("train").iloc[ix].station.tolist()
        assert set(names).isdisjoint(stations("test").station)
        lo = 2020
    data, hours, rows = collect(names, lo, 2021, workers=workers)
    path, manifest = destinations(role)
    pd.DataFrame(rows).to_csv(manifest, index=False)
    np.savez(
        path, z=data, count=hours, start=timeidx(f"{lo}-01-01"), names=np.asarray(names)
    )
    print(role, len(names), int(np.isfinite(data).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "roles",
        nargs="+",
        choices=[
            "cas_hourly",
            "cas_reference",
            "cas_test",
            "prior",
            "references",
            "sealed",
            "transfer",
        ],
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    PACK.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        if role == "cas_hourly":
            cas_hourly(args.workers)
        elif role.startswith("cas_"):
            assemble_cas(role, args.workers)
        else:
            assemble_ngl(role, args.workers)
