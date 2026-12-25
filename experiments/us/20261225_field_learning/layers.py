"""Layer integrals from supplied pressure-level files and IGRA. For evaluation only."""

import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from domain import HERE, H, US, GF, HIST, STORE, read, table, dump, digest

OLD = US / "20261224_sonde19"
sys.path.append(str(OLD))
import profiles19 as archive
from soundings import raw, archive as source

sys.path.append(str(H / "audit"))
from reintegrate import layer_data, wet, gravity, lower

LOCAL = GF / "sonde19"
OUT = STORE / "vertical"
OFFSETS = (100, 500, 1000)
QA = read(OLD / "provenance.json")["sha256"]


def checked(path):
    assert digest(path) == QA[Path(path).relative_to(Path.cwd()).as_posix()]
    return path


def integrate_to(heights, rate, z_station, offset, correction=None):
    """Wet path to an exact geometric limit for piecewise linear refractivity.

    height and offset are in metres, rate is in mm per metre. A signed
    short correction carries the launch back to the recorded station datum.
    """
    z = np.asarray(heights, float)
    v = np.asarray(rate, float)
    dz = np.diff(z)
    if len(z) < 2 or not np.all(dz >= 0) or v.shape != z.shape:
        raise ValueError("Nonmonotone heights or incompatible layers")
    limit = z_station + offset
    if limit > z[-1] or limit < z[0]:
        return np.nan, np.nan, np.nan
    corr = (z[0] - z_station) * v[0] if correction is None else correction
    dx = np.clip(limit - z[:-1], 0, dz)
    alpha = np.divide(dx, dz, out=np.zeros_like(dx), where=dz > 0)
    left = v[:-1] @ dx + corr
    result = left + 0.5 * (dx * alpha) @ (v[1:] - v[:-1])
    thickest = np.max(dz[dx > 0], initial=0.0)
    return float(result), float(thickest), float(left)


def igra(a, lat, H, record):
    p, t, e, dw = layer_data(a, lat)
    tv = t / (1 - 0.378 * e / p)
    dx = 287.05 / gravity(lat) * 0.5 * (tv[1:] + tv[:-1]) * np.log(p[:-1] / p[1:])
    v = wet(t, e)
    z = record.surface_z + np.r_[0.0, np.cumsum(dx)]
    np.testing.assert_allclose(dw, 0.5 * (v[1:] + v[:-1]) * dx, atol=2e-11, rtol=2e-11)
    recalc = dw.sum() + v[0] * (record.surface_z - H)
    error = abs(recalc - record.integral)
    if error > 1.0e-6:
        raise ValueError("Changed integration " + str(error))
    out = {"replay_error": error}
    for d in OFFSETS:
        val, gap, _ = integrate_to(z, v, H, d)
        assert np.isfinite(val) and val <= record.integral + 1e-5
        out[f"igra{d}"] = val
        out[f"gap{d}"] = gap
    return out


def local(x, lat, H, record):
    """Channels supplied by a *_met table. Exclude all column products."""
    surface = bool(
        len(x) >= 3
        and abs(x[0, 0] - record.surface_z) <= 0.51
        and abs(x[0, 2] - record.surface_p) <= 0.0200001
        and x[1, 0] > x[0, 0]
        and x[1, 2] < x[0, 2]
    )
    status, _ = lower(x, lat, surface)
    out = dict(qc_local=status, first_used=surface)
    if status != "pass":
        return out
    assert abs(x[0, 0] - H) < 1e-3
    start = 0 if surface else 1
    z, t, p, e = x[start:].T
    rate = wet(t, e)
    # Signed first segment in the supplied product can run down from
    # the nominal elevation to a slightly lower launch. Use its two endpoints.
    first = 0.0 if not start else (z[0] - H) * 0.5 * (wet(x[0, 1], x[0, 3]) + rate[0])
    for d in OFFSETS:
        val, gap, left = integrate_to(z, rate, H, d, first)
        out[f"local{d}"] = val
        out[f"localgap{d}"] = gap
        out[f"left{d}"] = left
    return out


def masks2019():
    a = pd.read_csv(checked(LOCAL / "profiles.csv"), parse_dates=["time"])
    sites = pd.read_csv(checked(LOCAL / "sites.csv"))
    directions = read(OLD / "protocol.json")["layouts"]
    st = pd.Index(sites.site).get_indexer(a.site)
    assert st.min() >= 0
    valid = np.ones(len(a), bool)
    for key in directions:
        with np.load(checked(LOCAL / f"kriging_{key}.npz")) as f:
            at = a.hour.values[:, None] - np.arange(7)
            idx = np.searchsorted(f["times"], at)
            np.testing.assert_array_equal(f["times"][idx], at)
            valid &= np.isfinite(f["p"][idx, st[:, None]]).all(1)
    assert valid.sum() == 5878
    selected = a[valid & a.integral.notna()].copy()
    assert len(selected) == 5481
    return sites, selected


def historical():
    sites, selected = masks2019()
    rows = []
    for location in sites.itertuples():
        st = location.site
        path = checked(Path.cwd() / "data/data/2019" / f"{st}_met")
        rawfile = checked(LOCAL / "noaa" / f"{st}.txt")
        cols = ["ELV", "TS", "PS", "WPS"]
        supplied = pd.read_csv(path, usecols=[0, 5, 6, 7, 8], parse_dates=[0])
        values = {
            key: v[cols].to_numpy(float)
            for key, v in supplied.groupby(supplied.columns[0], sort=False)
        }
        required = selected.loc[selected.site == st].set_index("time")
        for ts, delta, a in archive.parse(rawfile):
            if ts not in required.index:
                continue
            r = required.loc[ts]
            rows.append(
                dict(
                    station=st,
                    nominal=ts,
                    hour=r.hour,
                    integral=r.integral,
                    local_ground=r.local,
                    fallback=r.fallback,
                    **igra(a, location.lat, location.H, r),
                    **local(values[ts], location.lat, location.H, r),
                )
            )
    frame = pd.DataFrame(rows).sort_values(["hour", "station"])
    assert len(frame) == 5481 and not frame.duplicated(["station", "hour"]).any()
    return frame


def one_recent(work):
    st, lat, H0, required, sha = work
    assert digest(source(st)) == sha
    rows = []
    for ts, off, _, _, a in raw(st, 2022, 2026):
        if ts not in required.index:
            continue
        r = required.loc[ts]
        assert off == r.minutes
        rows.append(
            dict(
                station=st,
                nominal=ts,
                release=r.release,
                integral=r.integral,
                fallback=r.fallback,
                **igra(a, lat, H0, r),
            )
        )
    assert len(rows) == len(required), (st, len(rows), len(required))
    return rows


def recent():
    source_file = HIST / "soundings/igra_profiles.csv"
    a = pd.read_csv(source_file, parse_dates=["nominal", "release"])
    included = (
        (a.qc == "pass") & a.nominal.dt.hour.isin([0, 12]) & a.minutes.between(-120, 30)
    )
    eligible = included & (
        a.nominal.dt.year.between(2022, 2025) | a.release.dt.year.between(2022, 2025)
    )
    selected = a[eligible]
    files = pd.read_csv(H / "input_igra.csv").set_index("site")
    sites = pd.read_csv(H / "sonde_sites.csv")
    tasks = []
    for r in sites.itertuples():
        group = selected[selected.station == r.station].set_index("nominal")
        assert group.index.is_unique
        tasks.append((r.station, r.lat, r.H, group, files.loc[r.station, "sha256"]))
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part in pool.map(one_recent, tasks, chunksize=1):
            rows.extend(part)
            print("profiles", len(rows), flush=True)
    assert len(rows) == len(selected)
    return pd.DataFrame(rows).sort_values(["nominal", "station"])


def quality(frame, period):
    out = []
    for source_key in ("igra", "local") if period == "2019" else ("igra",):
        for d in OFFSETS:
            path = frame[f"{source_key}{d}"]
            gap = frame[("localgap" if source_key == "local" else "gap") + str(d)]
            for name, mask in (
                ("all", path.notna()),
                ("resolved", path.notna() & (gap <= 500)),
            ):
                p = path[mask]
                row = dict(
                    period=period,
                    source=source_key,
                    offset_m=d,
                    quality=name,
                    n=len(p),
                    sites=frame.station[mask].nunique(),
                    mean_mm=p.mean(),
                    fraction=np.median(p / frame.integral[mask]),
                    nonpositive=int((p <= 0).sum()),
                    median_max_gap_m=float(gap[mask].median()),
                )
                if source_key == "local":
                    comp = mask & (
                        frame[f"gap{d}"] <= 500 if name == "resolved" else True
                    )
                    err = path[comp] - frame[f"igra{d}"][comp]
                    row.update(
                        n_matched=len(err),
                        rmse_to_igra=np.sqrt(np.mean(err**2)),
                        bias_to_igra=np.mean(err),
                        mae_left=(frame[f"left{d}"][mask] - p).abs().mean(),
                    )
                out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    frames = {}
    info = {}
    for name, builder in [("2019", historical), ("2022-25", recent)]:
        file = OUT / f"layers_{name}.csv"
        df = builder()
        table(file, df)
        info[name] = dict(
            file=digest(file),
            rows=len(df),
            max_integral_error_mm=float(df.replay_error.max()),
        )
        if name == "2022-25":
            df = df[
                df.release.dt.year.between(2022, 2025)
                & df.release.dt.hour.isin((0, 11, 12, 23))
            ]
        frames[name] = quality(df, name)
        print(
            name,
            info[name],
            frames[name][
                ["source", "offset_m", "quality", "n", "mean_mm", "fraction"]
            ].to_string(index=False),
            flush=True,
        )
    table(HERE / "layer_quality.csv", pd.concat(frames.values(), ignore_index=True))
    files = [
        HERE / "layers.py",
        HERE / "vertical_plan.json",
        H / "soundings.py",
        H / "audit/reintegrate.py",
        H / "sonde_sites.csv",
        H / "input_igra.csv",
        HIST / "soundings/igra_profiles.csv",
        OLD / "provenance.json",
        OLD / "profiles19.py",
    ]
    dump(
        HERE / "layer_sources.json",
        dict(
            periods=info,
            sources={f.relative_to(Path.cwd()).as_posix(): digest(f) for f in files},
        ),
    )


if __name__ == "__main__":
    main()
