"""Independent reparse of the verification bins. No model or target input pathway."""

import argparse
import gzip
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd

from domain import HERE, H, HIST, frame, digest, dump, inputs, utc
from release import ARCHIVES, EVIDENCE, QUALITY, released, require_marker


def cartesian(lat, lon, height):
    phi, lam = np.radians([lat, lon])
    ellipsoid = 6378137.0
    flatten = 1 / 298.257223563
    ecc = flatten * (2 - flatten)
    normal = ellipsoid / np.sqrt(1 - ecc * np.sin(phi) ** 2)
    horiz = (height + normal) * np.cos(phi)
    return np.array(
        [
            horiz * np.cos(lam),
            horiz * np.sin(lam),
            ((1 - ecc) * normal + height) * np.sin(phi),
        ]
    )


def parse(data, sta, location, yr, doy):
    plain = gzip.decompress(data).decode("latin-1")
    coords = plain[
        plain.index("+TROP/STA_COORDINATES") : plain.index("-TROP/STA_COORDINATES")
    ]
    records = [r.split() for r in coords.splitlines() if r.split()[:1] == [sta]]
    if len(records) != 1:
        raise ValueError("Site identity")
    xyz = np.array([float(x) for x in records[0][4:7]])
    if xyz.size != 3 or not np.isfinite(xyz).all():
        raise ValueError("Invalid coordinates")
    if np.linalg.norm(xyz - location) > 100:
        return np.full(24, np.nan)
    block = plain[plain.index("+TROP/SOLUTION") : plain.index("-TROP/SOLUTION")]
    lines = [line for line in block.splitlines()[1:] if line.strip()]
    if not lines or [x.strip("*_") for x in lines[0].split()[:5]] != [
        "SITE", "EPOCH", "TROTOT", "SIG", "TRWET"
    ]:
        raise ValueError("Invalid wet-delay header")
    observations = {}
    for line in lines[1:]:
        parts = line.split()
        if parts[0] != sta:
            raise ValueError("Unexpected identifier")
        if not re.fullmatch(r"\d{2}:\d{3}:\d{5}", parts[1]):
            raise ValueError("Invalid timestamp format")
        year, day, ss = map(int, parts[1].split(":"))
        if year != yr % 100 or day != doy or ss < 0 or ss >= 86400 or ss % 300:
            raise ValueError("Invalid timestamp")
        wet = float(parts[4])
        observations.setdefault(ss, set()).add(wet if 0 <= wet <= 700 else None)
    if not observations:
        raise ValueError("Empty day")
    hours = [[] for _ in range(24)]
    for ss, levels in observations.items():
        if len(levels) == 1 and None not in levels:
            hours[ss // 3600].append(next(iter(levels)))
    return np.array([sum(v) / len(v) if len(v) >= 6 else np.nan for v in hours])


def reread(task, *, with_bad_days=False):
    name, year, pos, path, sha, cut = task
    if Path(path).resolve().is_relative_to(ARCHIVES.resolve()):
        require_marker()
    assert digest(path) == sha
    output = np.full(cut, np.nan, dtype="f4")
    invalid = []
    with zipfile.ZipFile(path) as z:
        for key in z.namelist():
            match = re.fullmatch(r"([A-Z0-9]{4})\.(\d{4})\.(\d{3})\.trop\.gz", key)
            if not match:
                if key.endswith("/"):
                    continue
                raise ValueError(key)
            site, yr, doy = match.groups()
            assert site == name and int(yr) == year
            base = 24 * (int(doy) - 1)
            if base >= cut:
                continue
            raw = z.read(key)
            try:
                values = parse(raw, site, pos, year, int(doy))
            except (ValueError, IndexError, EOFError, gzip.BadGzipFile):
                invalid.append(int(doy))
                continue
            output[base : base + 24] = values[: cut - base]
    if with_bad_days:
        return name, year, output, len(invalid)
    return name, year, output


def verify_reference():
    a = inputs()
    ref, _ = frame()
    inventory = pd.read_csv(
        H / "input_ngl.csv", dtype={"site": str}, keep_default_na=False
    )
    eligible = inventory[inventory.role.eq("references26") & inventory.status.eq(200)]
    first = utc("2026-01-01")
    for r in eligible.iloc[[0, 12, 28, 48, 81, 112, -1]].itertuples():
        k = np.flatnonzero(a["refs"] == r.site).item()
        sta = ref.iloc[k]
        start = first - int(a["start"])
        cut = int(a["ts"][-1]) + 7 - first
        task = (
            r.site,
            2026,
            cartesian(sta.lat, sta.lon, sta.height),
            HIST / f"ngl/references26/{r.site}.2026.trop.zip",
            r.sha256,
            cut,
        )
        _, _, x = reread(task)
        np.testing.assert_allclose(
            x, a["z"][start : start + cut, k], rtol=0, atol=3.1e-5, equal_nan=True
        )
        print(r.site, len(x), np.isfinite(x).sum(), flush=True)


def verify_target():
    sample, obs, _ = released()
    _, locations = frame()
    lookup = {
        r.station: cartesian(r.lat, r.lon, r.height) for r in locations.itertuples()
    }
    manifest = pd.read_csv(
        HERE / "query_files.csv", dtype={"station": str}, keep_default_na=False
    )
    rows = []
    hours = sample["ts"]
    last = int(hours[-1]) + 6
    dates = hours[:, None] + np.arange(7)
    check = np.full_like(obs, np.nan)
    for r in manifest.itertuples():
        if r.status == 404:
            continue
        first = utc(f"{r.year}-01-01")
        count = min(utc(f"{r.year+1}-01-01"), last + 1) - first
        path = ARCHIVES / f"{r.station}.{r.year}.trop.zip"
        rows.append((r.station, r.year, lookup[r.station], path, r.sha256, count))
    assert len(rows) == 296
    # Match the low CPU load of the primary parser while using independent code.
    quality = pd.read_csv(QUALITY, dtype={"station": str}, keep_default_na=False)
    counts = quality.set_index(["station", "year"], verify_integrity=True)
    for i, task in enumerate(rows):
        sta, yr, x, bad = reread(task, with_bad_days=True)
        assert counts.loc[(sta, yr), "bad_format"] == bad
        assert counts.loc[(sta, yr), "valid_hours_before_cut"] == np.isfinite(x).sum()
        index = locations.index[locations.station == sta].item()
        assert sample["names"][index] == sta
        positions = dates - utc(f"{yr}-01-01")
        sel = (positions >= 0) & (positions < len(x))
        block = check[:, index, :]
        block[sel] = x[positions[sel]]
        if (i + 1) % 50 == 0:
            print("independent reparse", i + 1, flush=True)
    valid = np.isfinite(check)
    np.testing.assert_array_equal(valid, np.isfinite(obs))
    diff = np.abs(obs[valid] - check[valid])
    assert diff.max() <= 3.1e-5
    report = dict(
        program=digest(HERE / "audit_record.py"),
        archives=len(rows),
        n=int(valid.sum()),
        absent=int((~valid).sum()),
        disagreements=int(np.count_nonzero(diff)),
        max_mm=float(diff.max()),
        median_mm=float(np.median(diff)),
    )
    dump(EVIDENCE / "record_check.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["reference", "target"])
    opts = parser.parse_args()
    if opts.mode == "reference":
        verify_reference()
    else:
        verify_target()
