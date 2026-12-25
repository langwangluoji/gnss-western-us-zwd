"""One release of held-site hourly wet delays after the publication of all forecasts.

Keep this parser separate from all training and forecasting modules. Run
--check-reference to validate the calendar and archive traversal against
an already used reference record. Only --release can open held observations.
"""

import argparse
import calendar
import gzip
import io
from pathlib import Path
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from domain import (
    HERE,
    STORE,
    H,
    HIST,
    frame,
    inputs,
    digest,
    read,
    dump,
    immutable,
    table,
    utc,
)
from seal import SEAL, TARGET, require_published, utc_now
from products import xyz, DIAGNOSTICS, read_ngl_file

OPENED = TARGET / "opened.json"
OBS = TARGET / "hourly_pairs.npz"
QUALITY = TARGET / "quality.csv"
RECEIPT = TARGET / "receipt.json"
EVIDENCE = HERE / "evidence"
ARCHIVES = STORE / "unopened"


def require_marker():
    if not __debug__ or not SEAL.is_file() or not OPENED.is_file():
        raise PermissionError("Forecasts must be sealed and published before release.")
    mark = read(OPENED)
    if len(mark["commit"]) != 40 or mark["seal"] != digest(SEAL):
        raise ValueError("Release marker does not match the registered seal.")
    return mark


def archive(path, expected, sta, year, pos, last):
    """Use precisely the hourly QC of the archived reference product.

    Restrict the traversal to days needed by the verification calendar.
    Retain no observations beyond the last verification bin.
    """
    start = utc(f"{year}-01-01")
    days = 365 + int(calendar.isleap(year))
    end = min(last - start + 1, days * 24)
    if end <= 0:
        raise ValueError("Empty calendar range")
    result = np.full((days, 24), np.nan, dtype="f4")
    info = np.zeros((days, len(DIAGNOSTICS)), dtype="i4")
    errors = []
    deltas = []
    if path is not None:
        path = Path(path).resolve()
        if path.is_relative_to(ARCHIVES.resolve()):
            require_marker()
        if digest(path) != expected:
            raise ValueError("Mismatched archive")
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                if item.is_dir():
                    continue
                name = item.filename.split(".")
                if name[:2] != [sta, str(year)] or name[3:] != ["trop", "gz"]:
                    raise ValueError(item.filename)
                doy = int(name[2])
                if doy < 1 or doy > days:
                    raise ValueError("Invalid day of year")
                if (doy - 1) * 24 >= end:
                    continue
                if info[doy - 1, 0]:
                    raise ValueError("Duplicate day")
                info[doy - 1, 0] = 1
                try:
                    _, flags, dist, values = read_ngl_file(
                        z.read(item), sta.encode(), year, doy, pos
                    )
                    result[doy - 1] = values
                    info[doy - 1, 1:] = flags
                    deltas.append(float(dist))
                except (ValueError, IndexError, EOFError, gzip.BadGzipFile) as ex:
                    info[doy - 1, 2] = 1
                    errors.append(f"{doy}: {type(ex).__name__}")
    series = result.reshape(-1)[:end]
    report = {k: int(v) for k, v in zip(DIAGNOSTICS, info.sum(0))}
    assert report["valid_hours"] == int(np.isfinite(result).sum())
    report.update(
        station=sta,
        year=year,
        archive=int(path is not None),
        sha256=expected,
        last_bin=start + end - 1,
        valid_hours_before_cut=int(np.isfinite(series).sum()),
        max_coord_delta_m=round(max(deltas), 3) if deltas else None,
        first_error=errors[0] if errors else "",
    )
    return series, report


def station(task):
    require_marker()
    i, sta, pos, paths, end = task
    data = []
    info = []
    for yr, path, sha in paths:
        values, meta = archive(path, sha, sta, yr, pos, end)
        data.append(values)
        info.append(meta)
    return i, np.concatenate(data), info


def select(hourly, times, first):
    idx = times[:, None] + np.arange(7) - first
    if idx.min() < 0 or idx.max() >= len(hourly):
        raise ValueError("Verification endpoint missing from calendar.")
    y = hourly[idx].transpose(0, 2, 1).copy()
    finite = y[np.isfinite(y)]
    assert np.all(finite >= 0) and np.all(finite <= 700)
    return y


def unpack():
    marker = require_marker()
    if RECEIPT.exists():
        raise RuntimeError("Verification labels already released")
    sample = inputs()
    ts = sample["ts"]
    start = utc("2025-01-01")
    cutoff = int(ts[-1]) + 6
    assert start == ts[0] and utc("2026-11-01") <= cutoff < utc("2026-11-02")
    _, targets = frame()
    assert np.array_equal(targets.station, sample["names"])
    files = pd.read_csv(
        HERE / "query_files.csv", dtype={"station": str}, keep_default_na=False
    ).set_index(["station", "year"])
    tasks = []
    for i, row in enumerate(targets.itertuples()):
        paths = []
        for year in (2025, 2026):
            file = files.loc[(row.station, year), :]
            path = (
                ARCHIVES / f"{row.station}.{year}.trop.zip"
                if file.status == 200
                else None
            )
            assert file.status in (200, 404)
            paths.append((year, path, file.sha256))
        tasks.append((i, row.station, xyz(row.lat, row.lon, row.height), paths, cutoff))
    matrix = np.full((cutoff - start + 1, len(targets)), np.nan, dtype="f4")
    qc = []
    with ProcessPoolExecutor(max_workers=4) as workers:
        for i, series, flags in workers.map(station, tasks, chunksize=2):
            assert len(series) == len(matrix)
            matrix[:, i] = series
            qc.extend(flags)
            if (i + 1) % 25 == 0:
                print("Verified station archives", i + 1, flush=True)
    y = select(matrix, ts, start)
    body = io.BytesIO()
    np.savez(body, y=y, ts=ts, names=sample["names"])
    immutable(OBS, body.getvalue())
    quality = pd.DataFrame(qc)
    table(QUALITY, quality)
    summary = quality.groupby("year")[
        ["archive", *DIAGNOSTICS, "valid_hours_before_cut"]
    ].sum()
    assert quality.archive.sum() == 296 and len(quality) == 300
    if quality.bad_format.sum():
        print("Malformed day records flagged and excluded.", flush=True)
    dump(
        RECEIPT,
        dict(
            seal=marker["seal"],
            published=marker["commit"],
            opened=marker["checked"],
            completed=utc_now(),
            last_bin=cutoff,
            shape=list(y.shape),
            data=digest(OBS),
            quality=digest(QUALITY),
            code=digest(HERE / "release.py"),
            totals={str(i): row.to_dict() for i, row in summary.iterrows()},
            valid_by_lead=np.isfinite(y).sum((0, 1)).tolist(),
            sites_by_lead=(np.isfinite(y).sum(0) >= 120).sum(0).tolist(),
        ),
    )
    print(read(RECEIPT), flush=True)


def released():
    mark = require_marker()
    data = read(RECEIPT)
    assert data["seal"] == mark["seal"] and data["published"] == mark["commit"]
    assert digest(OBS) == data["data"] and digest(QUALITY) == data["quality"]
    assert data["code"] == digest(HERE / "release.py")
    sample = inputs()
    _, sites = frame()
    with np.load(OBS) as packet:
        assert np.array_equal(packet["names"], sample["names"])
        assert np.array_equal(packet["ts"], sample["ts"])
        y = packet["y"].astype(float)
    assert list(y.shape) == data["shape"]
    return sample, y, sites.lat.to_numpy(float)


def check_reference():
    """Compare calendar truncation with already published reference-only data."""
    reference, _ = frame()
    archive_list = pd.read_csv(
        H / "input_ngl.csv", dtype={"site": str}, keep_default_na=False
    )
    series = inputs()
    last = int(series["ts"][-1]) + 6
    file = archive_list[
        archive_list.role.eq("references26") & archive_list.status.eq(200)
    ]
    for k in [0, len(file) // 2, len(file) - 1]:
        row = file.iloc[k]
        index = int(np.flatnonzero(series["refs"] == row.site)[0])
        site = reference.iloc[index]
        assert row.site == site.station
        path = HIST / f"ngl/references26/{row.site}.2026.trop.zip"
        v, info = archive(
            path, row.sha256, row.site, 2026, xyz(site.lat, site.lon, site.height), last
        )
        left = utc("2026-01-01") - int(series["start"])
        np.testing.assert_array_equal(v, series["z"][left : left + len(v), index])
        print(
            "reference check",
            row.site,
            len(v),
            info["valid_hours_before_cut"],
            flush=True,
        )


def release():
    if TARGET.exists() or OPENED.exists():
        raise RuntimeError("The first release is already recorded")
    proof = require_published()
    TARGET.mkdir(parents=True, exist_ok=False)
    dump(OPENED, proof)
    unpack()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-reference", action="store_true")
    group.add_argument("--release", action="store_true")
    group.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted, published release without changing the marker.",
    )
    args = parser.parse_args()
    if args.check_reference:
        check_reference()
    elif args.release:
        release()
    else:
        marker = require_marker()
        assert marker["seal"] == require_published()["seal"]
        unpack()
