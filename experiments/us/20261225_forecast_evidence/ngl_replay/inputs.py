"""Build the public-product sensitivity in an empty, separate workspace.

The original study is read-only. No CAS observations, local experiment
receipts, fitted weights or prior forecast arrays are used in this replay.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = HERE.parents[1] / "20261224_horizon90"
ROOT = H.parents[2]
WORK = Path("artifacts/ground_field_v2/horizon90")
REF = ("prior", "references")
TARGET = ("sealed", "transfer")
ROLES = REF + TARGET
CODES = ("layouts.json", "station_geometry.csv", "spatial_sites.csv", "ngl_plan.json")
NGL = "https://geodesy.unr.edu/gps_timeseries/IGS20/trop/{site}/{site}.{year}.trop.zip"


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(file, record):
    with file.open("x", encoding="utf8", newline="\n") as f:
        json.dump(record, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def inventory():
    out = {}
    with (H / "input_ngl.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            role, code, year = r["role"], r["site"], int(r["year"])
            if role not in ROLES:
                continue
            key = role, code, year
            check(
                code.isalnum() and code.isascii() and len(code) == 4 and key not in out,
                key,
            )
            check(r["status"] in ("200", "404"), key)
            if r["status"] == "200":
                check(len(r["sha256"]) == 64 and int(r["bytes"]) > 0, key)
            out[key] = r
    check(len(out) == 4564, "Unexpected input count")
    return out


def archive_file(source, role, code, year):
    return source / role / (code + "." + str(year) + ".trop.zip")


def original_paths():
    files = [*sorted(H.glob("*.py")), *(H / k for k in CODES)]
    return {q.name: q for q in files}


def setup(work, create=False):
    """The frozen implementation writes training summaries beside its source."""
    check(sys.flags.optimize == 0, "Use an interpreter with assertions enabled")
    work = work.resolve()
    check(
        work != ROOT and work != H and work != HERE and work != ROOT / WORK,
        "Use a fresh working directory",
    )
    if create:
        work.mkdir(exist_ok=False, parents=True)
        dst = work / "source"
        dst.mkdir()
        files = original_paths()
        for name, p in files.items():
            shutil.copyfile(p, dst / name)
        save(work / "sources.json", {name: sha(p) for name, p in files.items()})
    known = read(work / "sources.json")
    check(set(known) == set(original_paths()), "Unexpected source files")
    for name, key in known.items():
        check(sha(work / "source" / name) == key == sha(H / name), name)
    os.chdir(work)
    sys.path.insert(0, str(work / "source"))
    import daily

    check(daily.HERE == work / "source", "Unexpected experiment module")
    check(
        not daily.CONTRACT.exists() and not daily.RAW.exists(),
        "Unexpected historical archive",
    )
    return work


def verify_forecasts(work):
    first = read(work / "predictions.json")
    check(first["sources"] == sha(work / "sources.json"), "Source provenance")
    check(
        first["reference_record"] == sha(work / "references.json"),
        "Reference provenance",
    )
    for name, r in first["files"].items():
        p = (work / name).resolve()
        check(work in p.parents and sha(p) == r["digest"], name)
    check(len(first["files"]) == 32, "Expected 8 site-year sets and four methods")
    return first


def assemble(work, source, role, workers):
    from products import destinations, listing, properties, xyz, ngl_one
    from daily import timeidx
    import numpy as np
    from numpy.testing import assert_array_equal

    names, years = listing(role)
    meta = properties(role)
    check(list(meta.station) == names and role in ROLES, role)
    table = inventory()
    start = timeidx(f"{years[0]}-01-01")
    end = timeidx(f"{years[-1]+1}-01-01")
    n = len(names)
    data = np.full((end - start, n), np.nan, dtype="f4")
    hours = np.zeros_like(data, dtype="u1")
    tails = np.full((*data.shape, 4), np.nan, dtype="f4") if role in REF else None
    hourly = (
        np.full((*data.shape, 24), np.nan, dtype="f4") if role == "references" else None
    )
    files = 0
    size = 0
    tasks = []
    for yr in years:
        for row in meta.itertuples():
            r = table[role, row.station, yr]
            path = None
            if r["status"] == "200":
                path = archive_file(source, role, row.station, yr)
                check(
                    path.is_file() and path.stat().st_size == int(r["bytes"]), path.name
                )
                # ngl_one checks SHA-256 before unpacking a single entry.
                files += 1
                size += int(r["bytes"])
            tasks.append(
                (
                    role,
                    row.station,
                    yr,
                    xyz(row.lat, row.lon, row.height),
                    path,
                    r["sha256"],
                )
            )
    check(len(tasks) == sum(t[0] == role for t in table), role)
    invalid = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (z, count, rec, recent, _, full) in enumerate(
            pool.map(ngl_one, tasks, chunksize=3)
        ):
            j = i % n
            check(rec["station"] == names[j], rec["station"])
            t = timeidx(str(rec["year"]) + "-01-01") - start
            data[t : t + len(z), j] = z
            hours[t : t + len(z), j] = count
            if tails is not None:
                tails[t : t + len(z), j] = recent
            if hourly is not None:
                hourly[t : t + len(z), j] = full
            invalid += int(rec["bad_format"])
            if j == n - 1:
                print(
                    role,
                    rec["year"],
                    np.isfinite(data[t : t + len(z)]).sum(),
                    flush=True,
                )
    assert_array_equal(hours >= 18, np.isfinite(data))
    extra = {}
    if tails is not None:
        extra["recent"] = tails
    if hourly is not None:
        extra["hourly"] = hourly
    dest = destinations(role)[0] if role in REF else Path("observed_" + role + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    check(not dest.exists(), dest)
    np.savez(dest, z=data, count=hours, start=start, names=np.asarray(names), **extra)
    with (H / "frozen_outputs.csv").open(encoding="utf-8-sig") as stream:
        published = {r["relative"]: r["sha256"] for r in csv.DictReader(stream)}
    key = "series/" + dest.name
    digest = sha(dest)
    return dict(
        role=role,
        sites=n,
        archives=files,
        bytes=size,
        missing=len(tasks) - files,
        format_exclusions=invalid,
        valid_days=int(np.isfinite(data).sum()),
        digest=digest,
        published_match=digest == published[key] if key in published else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["references", "targets"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    base = a.archives.resolve()
    fresh = a.stage == "references"
    check(base.is_dir() and a.work.resolve() != base, "Archive root")
    check(1 <= a.workers <= 32, "Worker count")
    if not fresh:
        verify_forecasts(a.work.resolve())
    rows = inventory()
    roles = REF if fresh else TARGET
    for (r, code, year), record in rows.items():
        if r in roles and record["status"] == "200":
            f = archive_file(base, r, code, year)
            check(
                f.is_file() and f.stat().st_size == int(record["bytes"]),
                f"Missing or changed archive {f.name}",
            )
    work = setup(a.work, create=fresh)
    series = [assemble(work, base, r, a.workers) for r in roles]
    record = dict(utc=utc(), inventory=sha(H / "input_ngl.csv"), series=series)
    if not fresh:
        record["forecasts"] = sha(work / "predictions.json")
    save(work / (a.stage + ".json"), record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
