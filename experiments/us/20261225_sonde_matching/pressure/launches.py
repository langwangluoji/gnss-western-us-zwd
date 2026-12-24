"""Independent field and release-time check. These data are never model inputs."""

import argparse
import gzip
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "20261224_horizon90")]
import soundings as archive
from match_sites import (
    DIR,
    OUT,
    PREV,
    H,
    X,
    dump,
    require_release,
    require_seal,
    selected,
    sha,
    soundings,
)
from paired_daily import RECEIPT, read
from receiver import TABLE, locate
from verification import save_table

LOCAL = DIR / "check_pressure"
TRACE = LOCAL / "matched.csv"
M = HERE / "check.json"
EVIDENCE = HERE / "evidence"


def physics(temp, dew_depression, rh, pressure, lat):
    T = temp + 273.15
    assert 163 < T < 334 and 0 < pressure < 1100

    def sat(u):
        return 6.112 * np.exp(17.67 * u / (u + 243.5))

    if 0 <= dew_depression < 120:
        e = sat(temp - dew_depression)
    else:
        assert 0 <= rh <= 105
        e = sat(temp) * rh / 100
    assert 0 <= e < pressure
    tv = T / (1 - 0.378 * e / pressure)
    g = 9.780327 * (
        1
        + 0.0053024 * np.sin(np.deg2rad(lat)) ** 2
        - 0.0000058 * np.sin(np.deg2rad(2 * lat)) ** 2
    )
    nw = 22.1 * e / T + 373900.0 * e / T**2
    return tv, g, nw


def coefficient(lat, height):
    return 2.2768 / (
        1 - 0.00266 * np.cos(2 * np.deg2rad(lat)) - 0.00028 * height / 1000.0
    )


def surface_values(p, z, c, rh, dp, qs, rx):
    tv, g, nw = physics(c, dp, rh, p, qs.lat)
    dz = rx.height - qs.height
    hr = qs.H + dz
    pr = p * np.exp(-g * (hr - z) / (287.05 * tv))
    a = coefficient(rx.lat, hr)
    return dict(
        z_used=z,
        p_surface=p,
        height=dz,
        nw=nw,
        pr=pr,
        factor=a,
        dry=a * pr,
        wet_dz=0.001 * nw * dz,
        virtual=tv,
    )


def header(m):
    return pd.Timestamp(int(m[13:17]), int(m[18:20]), int(m[21:23]), int(m[24:26]))


def surfaces(qs, rx, valid, path):
    station = rx.sonde
    lookup = valid.set_index("nominal")
    assert lookup.index.is_unique
    want = set(lookup.index)
    # Skip atmospheric levels for all other releases. Do not reconstruct any new profile.
    rows = []
    with zipfile.ZipFile(path) as z, z.open(path.name[:-4]) as fp:
        current = None
        for line in fp:
            if current is not None:
                a = lookup.loc[current]
                assert int(line[1:2]) == 1
                p, height, c, rh, dp = [
                    int(line[i:j]) / f
                    for i, j, f in (
                        (9, 15, 100),
                        (16, 21, 1),
                        (22, 27, 10),
                        (28, 33, 10),
                        (34, 39, 10),
                    )
                ]
                assert abs(p - a.surface_p) < 1.0e-6 and (
                    height < -500 or height == a.surface_z
                )
                val = surface_values(p, float(a.surface_z), c, rh, dp, qs, rx)
                assert (
                    abs((a.surface_z - qs.H) * 0.001 * val["nw"] - a.height_corr)
                    < 1.0e-7
                )
                rows.append(dict(nominal=current, **val))
                current = None
                if len(rows) == len(lookup):
                    break
            elif line.startswith(b"#") and int(line[24:26]) < 24:
                if int(line[13:17]) < lookup.index.min().year:
                    continue
                if int(line[13:17]) > lookup.index.max().year:
                    break
                t = header(line)
                if t in want:
                    assert line[1:12] == station.encode()
                    hr = int(line[27:29])
                    minute = int(line[29:31])
                    r = lookup.loc[t, "release"]
                    assert r.hour == hr and r.minute == minute
                    current = t
    assert len(rows) == len(lookup)
    return pd.DataFrame(rows)


def gnss_day(buf, code, year, doy):
    block = (
        gzip.decompress(buf)
        .split(b"+TROP/SOLUTION", 1)[1]
        .split(b"-TROP/SOLUTION", 1)[0]
    )
    r = block.strip().splitlines()
    assert [v.strip(b"*_") for v in r[0].split()[:5]] == [
        b"SITE",
        b"EPOCH",
        b"TROTOT",
        b"SIG",
        b"TRWET",
    ]
    seq = [v.split(maxsplit=5) for v in r[1:] if v.strip()]
    prefix = f"{year%100:02}:{doy:03}:".encode()
    assert all(row[0] == code.encode() and row[1][:-5] == prefix for row in seq)
    t = np.asarray([int(row[1][-5:]) for row in seq])
    drywet = np.asarray([(float(row[2]), float(row[4])) for row in seq])
    assert len(t) == len(np.unique(t)) and np.all(
        (t % 300 == 0) & (t < 86400) & (t >= 0)
    )
    valid = np.isfinite(drywet[:, 1]) & (drywet[:, 1] >= 0) & (drywet[:, 1] <= 700)
    a = np.full((288, 2), np.nan)
    a[t[valid] // 300] = drywet[valid]
    return a


def observed(grid, minute, previous):
    hour = grid[minute // 60 * 12 : minute // 60 * 12 + 12]
    d = hour[np.isfinite(hour[:, 1])]
    assert len(d) >= 6 and np.isfinite(d).all()
    mean = d.mean(0)
    assert abs(mean[1] - previous) < 5e-5 and 1000 < mean[0] < 3300
    off = np.arange(288) * 300 - minute * 60
    ok = (np.abs(off) <= 180) & np.isfinite(grid).all(1)
    if ok.any():
        k = np.argmin(np.where(ok, np.abs(off), 999999))
        t, h = grid[k]
        delta = int(off[k])
    else:
        t, h, delta = np.nan, np.nan, np.nan
    return dict(T=mean[0], Hw=mean[1], sampled_total=t, sampled_wet=h, seconds=delta)


def receiver_rows(f, station):
    table = pd.read_csv(TABLE, dtype={"station": str})
    d = table[table.station == station].set_index("year")
    result = []
    for y, q in f.groupby(f.release.dt.year):
        row = d.loc[y]
        assert row.status == 200
        file = locate(SimpleNamespace(**row.to_dict(), year=y))
        assert sha(file) == row.sha256
        with zipfile.ZipFile(file) as z:
            members = {
                int(k.split(".")[2]): k for k in z.namelist() if not k.endswith("/")
            }
            for doy, r in q.groupby(q.release.dt.dayofyear):
                a = gnss_day(z.read(members[doy]), station, y, doy)
                for p in r.itertuples():
                    v = observed(
                        a, p.release.hour * 60 + p.release.minute, p.original_hour
                    )
                    result.append(dict(release=p.release, **v))
    return pd.DataFrame(result)


def previous_tables():
    return [
        OUT / "soundings/igra_profiles.csv",
        OUT / "soundings/local_profiles.csv",
        PREV / "observed_sondes/igra.csv",
    ]


def profile_data():
    read_cols = (
        "station nominal release qc integral surface_p surface_z height_corr".split()
    )
    a = pd.concat(
        [
            pd.read_csv(p, usecols=read_cols, parse_dates=["nominal", "release"])
            for p in previous_tables()
        ],
        ignore_index=True,
    )
    a = a[(a.qc == "pass") & a.release.notna() & a.nominal.dt.hour.isin([0, 12])]
    assert not a.duplicated(["station", "nominal"]).any()
    return a


def metadata():
    h = pd.read_csv(H / "input_igra.csv").rename(columns={"site": "station"})
    x = pd.read_csv(X / "igra_sources.csv")
    return pd.concat([h, x]).set_index("station").sha256


def worker(job):
    sid, f, expected = job
    rx = selected().set_index("receiver", drop=False)
    row = rx.loc[sid]
    site = soundings(row.region).set_index("station", drop=False).loc[row.sonde]
    file = (
        archive.archive(row.sonde)
        if row.region == "west"
        else PREV / "igra" / (row.sonde + "-data.txt.zip")
    )
    assert sha(file) == expected
    v = surfaces(site, row, f, file)
    w = receiver_rows(f, sid)
    data = f.merge(v, on="nominal", validate="one_to_one").merge(
        w, on="release", validate="one_to_one"
    )
    assert len(data) == len(f)
    data["receiver"] = sid
    data["D"] = data["T"] - data.Hw
    data["Sstar"] = data.integral - data.wet_dz
    data["Wstar"] = data["T"] - data.dry
    data["at_site"] = data.Wstar + data.wet_dz
    data["apparent_dry"] = data.D - data.dry
    data["remaining"] = data.Sstar - data.Wstar
    np.testing.assert_allclose(
        data.integral - data.Hw,
        data.wet_dz + data.remaining + data.apparent_dry,
        rtol=0,
        atol=1.0e-9,
    )
    data["station"] = row.sonde
    print(sid, len(data), int(data.sampled_wet.notna().sum()), flush=True)
    return data


def bind():
    files = [
        *previous_tables(),
        RECEIPT,
        TABLE,
        HERE / "design.json",
        HERE / "launches.py",
        HERE.parent / "paired_daily.py",
        H / "input_igra.csv",
        X / "igra_sources.csv",
        H / "sonde_sites.csv",
        X / "sonde_geometry.csv",
        HERE.parent / "selection.json",
    ]
    return {p.name: sha(p) for p in files}


def split_days(f):
    frames = []
    for tag, k in [("lo", "H1"), ("hi", "H2")]:
        v = f[
            ["station", "date", "receiver", "panel", "region", "radius", tag, k]
        ].rename(columns={tag: "release", k: "original_hour"})
        v["release"] = pd.to_datetime(v.release)
        frames.append(v)
    return pd.concat(frames, ignore_index=True)


def run(workers):
    require_release()
    require_seal()
    LOCAL.mkdir(parents=True, exist_ok=True)
    assert not M.exists()
    sample = read()
    a = split_days(sample)
    keys = ["station", "release"]
    old = a.drop_duplicates(keys)[keys + ["original_hour"]]
    assert len(a.drop_duplicates(keys + ["original_hour"])) == len(old)
    prof = profile_data()
    raw = old.merge(prof, on=keys, validate="one_to_one")
    assert len(raw) == len(old)
    m = metadata()
    jobs = [
        (p.receiver, raw[raw.station == p.sonde].copy(), m.loc[p.sonde])
        for p in selected().itertuples()
        if (raw.station == p.sonde).any()
    ]
    with ProcessPoolExecutor(workers) as pool:
        values = list(pool.map(worker, jobs))
    d = pd.concat(values, ignore_index=True)
    assert len(d) == len(raw)
    d.to_csv(TRACE, index=False, lineterminator="\n")
    q = (
        d.groupby(["station", "receiver"])
        .agg(
            releases=("nominal", "size"),
            instant=("sampled_wet", "count"),
            min_year=("nominal", lambda x: x.dt.year.min()),
            max_year=("nominal", lambda x: x.dt.year.max()),
        )
        .reset_index()
    )
    rec = dict(
        inputs=bind(),
        matched=sha(TRACE),
        releases=len(d),
        repeated=len(a) - len(d),
        closest=int(q.instant.sum()),
        max_hour_mm=float((d.Hw - d.original_hour).abs().max()),
        support=sha(save_table(q, "support", EVIDENCE)),
    )
    dump(rec, M)
    print(rec["releases"], rec["repeated"], rec["max_hour_mm"], flush=True)


def verified():
    meta = json.loads(M.read_bytes())
    assert bind() == meta["inputs"] and sha(TRACE) == meta["matched"]
    return pd.read_csv(
        TRACE, parse_dates=["nominal", "release"], float_precision="round_trip"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    run(a.parse_args().workers)
