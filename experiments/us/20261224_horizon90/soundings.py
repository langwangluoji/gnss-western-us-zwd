"""Verification-only processing of IGRA profiles and the user's local 2014–19 ZWD."""

import argparse
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from daily import GF, HERE, OUT, sha

sys.path.insert(0, str(HERE.parent / "20261224_sonde19"))
from profiles19 import integrate

DIR = OUT / "soundings"
STATIONS = HERE / "sonde_sites.csv"
LOCAL = Path("data/data")
OLD = GF / "sonde19" / "noaa"


def archive(st):
    file = st + "-data.txt.zip"
    if (OLD / file).exists():
        return OLD / file
    return OUT / "extra/noaa" / file


def era_lines(st, lo, hi):
    """Decompress in blocks. Interpret profile levels only inside the specified years."""
    if hi > 2019:
        from freeze import require_seal

        require_seal()
    path = archive(st)
    tag = b"#" + st.encode() + b" "
    with zipfile.ZipFile(path) as z, z.open(path.name[:-4]) as inp:
        inside = False
        buf = b""
        for data in iter(lambda: inp.read(1048576), b""):
            a = buf + data
            last = a.rfind(b"\n")
            if last < 0:
                buf = a
                continue
            frame = a[: last + 1]
            buf = a[last + 1 :]
            if not inside:
                k = frame.rfind(tag)
                if k < 0 or int(frame[k + 13 : k + 17]) < lo:
                    continue
                for line in frame.splitlines():
                    if line.startswith(tag):
                        yr = int(line[13:17])
                        if yr > hi:
                            return
                        if yr >= lo:
                            inside = True
                    if inside:
                        yield line
                continue
            for line in frame.splitlines():
                if line.startswith(tag) and int(line[13:17]) > hi:
                    return
                yield line
        if inside and buf and (not buf.startswith(tag) or int(buf[13:17]) <= hi):
            yield buf


def raw(st, lo, hi):
    rows = iter(era_lines(st, lo, hi))
    for head in rows:
        assert head.startswith(b"#" + st.encode()) and lo <= int(head[13:17]) <= hi
        if head[13:17] == b"2026" and head[18:26] != b"01 01 00":
            return
        h = int(head[24:26])
        n = int(head[32:36])
        levels = [next(rows) for _ in range(n)]
        if h == 99:
            continue
        ts = pd.Timestamp(int(head[13:17]), int(head[18:20]), int(head[21:23]), h)
        hhmm = int(head[27:31])
        release = (
            ((hhmm // 100 * 60 + hhmm % 100 - 60 * h + 720) % 1440 - 720)
            if 0 <= hhmm // 100 < 24 and 0 <= hhmm % 100 < 60
            else np.nan
        )
        lat = int(head[55:62]) / 1e4
        lon = int(head[63:71]) / 1e4
        a = np.asarray(
            [
                [
                    int(v[1:2]),
                    int(v[9:15]) / 100,
                    int(v[16:21]),
                    int(v[22:27]) / 10,
                    int(v[28:33]) / 10,
                    int(v[34:39]) / 10,
                ]
                for v in levels
                if v[0:1] != b"3"
            ]
        )
        yield ts, release, lat, lon, a


def local_records(st, lo, hi):
    recs = []
    files = []
    for yr in range(lo, hi + 1):
        file = LOCAL / str(yr) / (st + "_met")
        if not file.exists():
            continue
        df = pd.read_csv(file, usecols=[0, 3, 4, 5, 9, 10, 11], parse_dates=[0])
        df.rename(columns={df.columns[0]: "nominal"}, inplace=True)
        a = df.loc[~df.nominal.duplicated()].set_index("nominal")
        assert np.allclose(a.ZTD, a.ZWD + a.ZHD, atol=0.001)
        assert a.ZWD.between(0, 600).all()
        recs.append(a[["LAT", "LON", "ELV", "ZWD"]].copy())
        files.append([st, yr, len(a), sha(file)])
    if not recs:
        return None, files
    d = pd.concat(recs, axis=0)
    assert d.index.is_unique
    return d, files


def process(args):
    site, lo, hi, history = args
    st = site.station
    if history:
        assert hi <= 2019 and site["sample"] == "local"
    rows = []
    profiles = list(raw(st, lo, hi))
    heights = {}
    for year in range(lo, hi + 1):
        a0 = [
            a[0, 2]
            for t, off, lat, lon, a in profiles
            if t.year == year
            and a.size
            and a[0, 0] == 1
            and abs(a[0, 2] - site.H) <= 60
        ]
        heights[year] = float(np.median(a0)) if a0 else site.H
    for t, off, lat, lon, a in profiles:
        # One threshold for both the historical and held periods.
        km = 111.0 * np.hypot(
            lat - site.lat, (lon - site.lon) * np.cos(np.deg2rad(site.lat))
        )
        if km > 10.0:
            v = {"qc": "relocation"}
        else:
            v = integrate(a, site.H, site.lat, heights[t.year])
        actual = t + pd.Timedelta(minutes=off) if np.isfinite(off) else pd.NaT
        rows.append(
            dict(station=st, nominal=t, release=actual, minutes=off, km=km, **v)
        )
    df = pd.DataFrame(rows)
    assert not df.nominal.duplicated().any()
    files = []
    if history:
        obs, files = local_records(st, lo, hi)
        if obs is not None:
            diff = np.abs(obs.ELV - site.H)
            # Local verification compares only identical reference heights.
            common = (
                (diff < 0.51)
                & (np.abs(obs.LAT - site.lat) < 0.01)
                & (np.abs(obs.LON - site.lon) < 0.01)
            )
            df = df.merge(
                obs.assign(same_surface=common),
                left_on="nominal",
                right_index=True,
                how="outer",
                validate="one_to_one",
            )
            df["station"] = st
            df["qc"] = df.qc.fillna("unmatched")
    return df, files


def daily_records(df, cases):
    """00/12 UTC soundings on the launch day. Preserve nominal and single-profile sensitivity."""
    d = df.loc[(df.qc == "pass") & df.nominal.dt.hour.isin([0, 12])].copy()
    out = []
    for k in cases:
        q = d.copy()
        actual = k in ["pair", "single", "known", "strict"]
        if actual:
            q = q[q.minutes.between(-120, 30)].copy()
            refs = q.release
        else:
            refs = q.nominal
        q["date"] = refs.dt.normalize()
        if k == "known":
            q = q[q.fallback == 0].copy()
        if k == "strict":
            q = q[q.top <= 100.0].copy()
        grp = q.groupby(["station", "date"])
        score = grp.agg(
            z=("integral", "mean"),
            n=("integral", "size"),
            lo=("release", "min"),
            hi=("release", "max"),
        )
        if k in ["pair", "known", "strict", "nominal_pair"]:
            score = score[score.n == 2]
            if actual:
                diff = (score.hi - score.lo) / pd.Timedelta(hours=1)
                score = score[diff.between(8, 16)]
        out.append(score.reset_index().assign(case=k))
    return pd.concat(out, ignore_index=True)


def summarize_history(df):
    rec = df[df.ZWD.notna()].copy()
    rec["diff"] = rec.integral - rec.ZWD
    rec["year"] = rec.nominal.dt.year
    results = []
    for label, x in list(rec.groupby("year")) + [("all", rec)]:
        good = x[(x.qc == "pass") & x.same_surface.eq(True)].copy()
        for method, g in [("all", good), ("reported_height", good[good.fallback == 0])]:
            v = g["diff"]
            results.append(
                dict(
                    year=label,
                    sample=method,
                    local=len(x),
                    matched=int(x.qc.ne("unmatched").sum()),
                    same_height=int(x.same_surface.eq(True).sum()),
                    passed=len(g),
                    stations=g.station.nunique(),
                    mean=v.mean(),
                    median_absolute=v.abs().median(),
                    mae=v.abs().mean(),
                    p95_absolute=v.abs().quantile(0.95),
                    rmse=np.sqrt((v**2).mean()),
                    over10=(v.abs() > 10).sum(),
                    max_abs=v.abs().max(),
                )
            )
    r = pd.DataFrame(results)
    print(r.round(4).to_string(index=False))
    r.to_csv(HERE / "local_profile_check.csv", index=False, float_format="%.6f")


def main(held):
    DIR.mkdir(exist_ok=True, parents=True)
    sites = pd.read_csv(STATIONS)
    if not held:
        sites = sites[sites["sample"] == "local"]
        lo, hi, prefix = 2014, 2019, "local"
    else:
        from freeze import require_seal

        require_seal()
        lo, hi, prefix = 2021, 2026, "igra"
    files = []
    frames = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for res, src in pool.map(
            process, [(s, lo, hi, not held) for _, s in sites.iterrows()]
        ):
            frames.append(res)
            files.extend(src)
            print(
                res.station.iloc[0], len(res), int((res.qc == "pass").sum()), flush=True
            )
    df = pd.concat(frames, ignore_index=True)
    if held:
        df = df[df.nominal < pd.Timestamp("2026-01-02")].copy()
    df.to_csv(DIR / (prefix + "_profiles.csv"), index=False)
    tab = pd.crosstab([df.station, df.nominal.dt.year], df.qc)
    if held:
        tab = tab[tab.index.get_level_values(1) <= 2025]
    tab.to_csv(HERE / (prefix + "_qc.csv"))
    if not held:
        pd.DataFrame(files, columns="station year nominal sha256".split()).to_csv(
            HERE / "local_input.csv", index=False
        )
        summarize_history(df)
        # Separate archive cross-check for the frozen 2019 daily forecasts.
        a = df[df.ZWD.notna() & df.nominal.dt.hour.isin([0, 12])].copy()
        a["date"] = a.nominal.dt.normalize()
        b = a.groupby(["station", "date"]).ZWD.agg(["size", "mean"]).reset_index()
        b[b["size"] == 2].to_csv(DIR / "local_nominal.csv", index=False)
    d = daily_records(df, ["pair", "single", "known", "strict", "nominal_pair"])
    d = d[d.date.between(f"{lo}-01-01", f"{hi if not held else 2025}-12-31")]
    d.to_csv(DIR / (prefix + "_daily.csv"), index=False)
    print(pd.crosstab(d.date.dt.year, d.case), flush=True)
    pd.crosstab([d.station, d.date.dt.year], d.case).to_csv(
        HERE / (prefix + "_coverage.csv")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--held", action="store_true")
    main(p.parse_args().held)
