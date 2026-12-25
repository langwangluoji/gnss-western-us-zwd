"""Integrate wet-refractivity-weighted horizontal wind at western launches.

Only observational files are read. The mean is relative to true east and
north in physical km/h. Scores rotate vectors to the projection separately.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from domain import H, HERE, STORE, dump, read, digest, table
from vertical_score import observations, predicted
from vertical_issue import LOCAL, OLD

HOME = STORE / "wind/profiles"
META = HERE / "wind_profiles.json"
PERIODS = ("2019", "2022-25")
N = {"2019": 5481, "2022-25": 39438}


def pressure_data(lines):
    """Use 1-based 41:45 WDIR, 47:51 WSPD from IGRA v2.2."""
    return np.array(
        [
            [
                int(v[1:2]),
                int(v[9:15]) / 100,
                int(v[16:21]),
                int(v[22:27]) / 10,
                int(v[28:33]) / 10,
                int(v[34:39]) / 10,
                int(v[40:45]),
                int(v[46:51]),
            ]
            for v in lines
            if v[:1] in (b"1", b"2")
        ],
        dtype=float,
    ).reshape((-1, 8))


def wind_from(degrees, tenths_ms):
    angle = np.deg2rad(degrees)
    speed = 0.36 * np.asarray(tenths_ms, float)
    return -speed[..., None] * np.stack([np.sin(angle), np.cos(angle)], -1)


def at_pressure(levels, pressure, gap=0.15):
    """No wind reporting is imputed outside measured brackets."""
    measured = np.asarray(levels, float)
    p = np.asarray(pressure, float)
    out = np.full((len(p), 2), np.nan)
    ok = (
        (measured[:, 1] > 0)
        & (measured[:, 1] < 1100)
        & (measured[:, 6] >= 0)
        & (measured[:, 6] <= 360)
        & (measured[:, 7] >= 0)
    )
    if not np.any(ok):
        return out
    known = measured[ok]
    pw, ix = np.unique(known[:, 1], return_index=True)
    velocities = wind_from(known[ix, 6], known[ix, 7])
    right = np.searchsorted(pw, p)
    hi = right.clip(0, len(pw) - 1)
    exact = pw[hi] == p
    out[exact] = velocities[hi[exact]]
    lo = (right - 1).clip(0, len(pw) - 1)
    width = np.log(pw[hi] / pw[lo])
    good = (~exact) & (width > 0) & (width <= gap)
    weight = (np.log(p[good] / pw[lo[good]]) / width[good])[:, None]
    out[good] = velocities[lo[good]] * (1 - weight) + velocities[hi[good]] * weight
    return out


def weighted(rate, dz, u):
    """Integrate N_w times wind and N_w on the same observed segments."""
    if len(rate) != len(u) or len(dz) != len(rate) - 1 or not np.all(dz > 0):
        raise ValueError("Invalid thermodynamic heights")
    valid = np.isfinite(u).all(1)
    use = valid[:-1] & valid[1:]
    weights = 0.5 * dz * (rate[:-1] + rate[1:])
    mass = float(weights[use].sum())
    total = float(weights.sum())
    if not total > 0:
        raise ValueError("Empty wet column")
    if not mass > 0:
        return np.full(2, np.nan), 0.0, total
    value = rate[:, None] * u
    avg = (0.5 * dz[use] @ (value[:-1][use] + value[1:][use])) / mass
    return avg, mass / total, total


def grid_matrix(latitude, longitude):
    """Local east/north (km) to projected x/y (km), WGS84 30/45 LCC."""
    ecc = np.sqrt(1 - (1 - 1 / 298.257223563) ** 2)

    def factors(phi):
        angle = np.deg2rad(phi)
        v = ecc * np.sin(angle)
        m = np.cos(angle) / np.sqrt(1 - v * v)
        t = np.tan(np.pi / 4 - angle / 2) / ((1 - v) / (1 + v)) ** (ecc / 2)
        return m, t

    m1, t1 = factors(30)
    m2, t2 = factors(45)
    m, t = factors(latitude)
    n = np.log(m1 / m2) / np.log(t1 / t2)
    scale = m1 / m * (t / t1) ** n
    rotation = n * np.deg2rad(np.asarray(longitude) + 117.5)
    c = scale * np.cos(rotation)
    s = scale * np.sin(rotation)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def selection(period):
    # Use the same kriging availability mask as the published integration check.
    ref = observations(period, "nominal" if period == "2019" else "release")
    _, eligible = predicted(ref, period, ("kriging",))
    assert len(eligible) == N[period]
    eligible["nominal"] = pd.to_datetime(eligible.nominal)
    assert not eligible.duplicated(["station", "nominal"]).any()
    return eligible.reset_index(drop=True)


def records(blocks, station, want):
    it = iter(blocks)
    for head in it:
        if not head.startswith(b"#" + station.encode() + b" "):
            raise ValueError("Mismatched sounding header")
        n = int(head[32:36])
        rows = [next(it) for _ in range(n)]
        h = int(head[24:26])
        if h == 99:
            continue
        valid = pd.Timestamp(int(head[13:17]), int(head[18:20]), int(head[21:23]), h)
        if valid not in want:
            continue
        yield valid, pressure_data(rows)
        if valid == want.max():
            return


def parse_launch(rec, level, lat, H):
    from layers import layer_data, gravity, wet

    p, t, e, dw = layer_data(level[:, :6], lat)
    tv = t / (1 - 0.378 * e / p)
    dz = (287.05 / gravity(lat)) * 0.5 * (tv[1:] + tv[:-1]) * np.log(p[:-1] / p[1:])
    rate = wet(t, e)
    u = at_pressure(level, p)
    mean, frac, total = weighted(rate, dz, u)
    extra = rate[0] * (rec.surface_z - H)
    error = max(abs(total - dw.sum()), abs(total + extra - rec.integral))
    if error > 1e-6 or not (0 <= frac <= 1 + 1e-12):
        raise ValueError("Column failed replay")
    return dict(
        share=min(frac, 1.0),
        east=mean[0],
        north=mean[1],
        low_east=u[0, 0],
        low_north=u[0, 1],
        replay=error,
        levels=len(p),
        wind_levels=int(np.isfinite(u).all(1).sum()),
    )


def get_values(task):
    from layers import source, HIST
    from soundings import era_lines

    period, st, lat, H0, required, sha = task
    if period == "2019":
        file = LOCAL / "noaa" / (st + ".txt")
        obs = pd.read_csv(LOCAL / "profiles.csv", parse_dates=["time"])
        obs = obs[obs.site == st].set_index("time")
    else:
        file = source(st)
        obs = pd.read_csv(HIST / "soundings/igra_profiles.csv", parse_dates=["nominal"])
        obs = obs[obs.station == st].set_index("nominal")
    assert digest(file) == sha and required.index.is_unique

    # Restrict the NOAA reader to profiles in the existing validation tables.
    def extract(lines):
        out = []
        for ts, level in records(lines, st, required.index):
            rec = obs.loc[ts]
            exp = required.loc[ts]
            if abs(rec.integral - exp.integral) > 1e-6 or rec.qc != "pass":
                raise ValueError("Invalid rejoin")
            values = parse_launch(rec, level, lat, H0)
            out.append(dict(station=st, nominal=ts, hour=exp.hour, **values))
        assert len(out) == len(required), (st, len(out), len(required))
        return out

    if period == "2019":
        with file.open("rb") as reader:
            return extract(reader)
    return extract(era_lines(st, 2022, 2026))


def metadata(period):
    if period == "2019":
        return pd.read_csv(LOCAL / "sites.csv").rename(columns={"site": "station"})
    return pd.read_csv(H / "sonde_sites.csv")


def tasks(period):
    sel = selection(period)
    meta = metadata(period).set_index("station")
    archive = read(OLD / "provenance.json")["sha256"]
    inputs = pd.read_csv(H / "input_igra.csv").set_index("site")
    for st, group in sel.groupby("station"):
        lat, H0 = meta.loc[st, ["lat", "H"]].astype(float)
        sha = (
            archive[(LOCAL / "noaa" / (st + ".txt")).relative_to(Path.cwd()).as_posix()]
            if period == "2019"
            else inputs.loc[st, "sha256"]
        )
        yield (period, st, lat, H0, group.set_index("nominal"), sha)


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    archive = read(OLD / "provenance.json")["sha256"]
    doc = {
        "code": digest(HERE / "wind_profiles.py"),
        "plan": digest(HERE / "wind_plan.json"),
        "format": digest(LOCAL / "noaa/format.txt"),
        "records": {},
    }
    assert (
        doc["format"]
        == archive[(LOCAL / "noaa/format.txt").relative_to(Path.cwd()).as_posix()]
    )
    summary = []
    for period in PERIODS:
        todo = list(tasks(period))
        with ProcessPoolExecutor(max_workers=3) as pool:
            data = []
            for entry in pool.map(get_values, todo):
                data.extend(entry)
                print(period, entry[0]["station"], len(entry), flush=True)
        df = pd.DataFrame(data).sort_values(["hour", "station"]).reset_index(drop=True)
        keys = ["station", "nominal", "hour"]
        pd.testing.assert_frame_equal(
            df[keys], selection(period)[keys], check_dtype=False, check_freq=False
        )
        assert np.isfinite(df.loc[df.share >= 0.9, ["east", "north"]]).all().all()
        dst = HOME / (period + ".csv")
        table(dst, df)
        doc["records"][period] = dict(
            file=digest(dst),
            rows=len(df),
            admitted=int((df.share >= 0.9).sum()),
            original={st: sha for _, st, _, _, _, sha in todo},
            replay_max_mm=float(df.replay.max()),
        )
        for st, grp in df.groupby("station"):
            good = grp.share >= 0.9
            summary.append(
                dict(
                    period=period,
                    station=st,
                    n=len(grp),
                    wind=int(good.sum()),
                    low=int((good & grp.low_east.notna()).sum()),
                    median_fraction=grp.share.median(),
                    minimum_share=grp.share.min(),
                    median_n=grp.levels.median(),
                    median_recovered=grp.wind_levels.median(),
                )
            )
        print(period, len(df), doc["records"][period]["admitted"], flush=True)
    table(HERE / "wind_profile_support.csv", pd.DataFrame(summary))
    dump(META, doc)


if __name__ == "__main__":
    main()
