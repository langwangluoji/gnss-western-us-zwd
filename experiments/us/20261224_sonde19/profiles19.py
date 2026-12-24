"""Match the local product to IGRA v2.2 by station and nominal UTC, reintegrate in log pressure."""

from pathlib import Path

import numpy as np
import pandas as pd

from fetch import root


def parse(path):
    with path.open("rb") as f:
        for header in f:
            assert header.startswith(b"#") and header[13:17] == b"2019"
            levels = [next(f) for _ in range(int(header[32:36]))]
            hh = int(header[24:26])
            if hh == 99:
                continue
            ts = pd.Timestamp(2019, int(header[18:20]), int(header[21:23]), hh)
            rel = int(header[27:31])
            dt = (
                np.nan
                if rel % 100 >= 60 or rel // 100 >= 24
                else (rel // 100 * 60 + rel % 100 - hh * 60 + 720) % 1440 - 720
            )
            yield ts, dt, np.array(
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


def integrate(a, H, lat, fallback):
    # Pressure in hPa, temperature and dew-point depression in deg C.
    if not a.size or a[0, 0] != 1:
        return {"qc": "surface"}
    _, p, z, c, rh, dp = a.T
    valid = (
        (p > 0)
        & (p < 1100)
        & (c > -110)
        & (c < 60)
        & (((dp >= 0) & (dp < 120)) | ((rh >= 0) & (rh <= 105)))
    )
    if not valid[0] or valid.sum() < 10:
        return {"qc": "humidity"}
    absent = z[0] < -500
    z0 = fallback if absent else z[0]
    if not np.isfinite(z0) or abs(z0 - H) > 60:
        return {"qc": "height"}
    p, c, rh, dp = [v[valid] for v in (p, c, rh, dp)]
    if (np.diff(p) > 0).any() or p[-1] > 200:
        return {"qc": "top"}
    ok = np.r_[True, np.diff(p) < 0]
    p, c, rh, dp = [v[ok] for v in (p, c, rh, dp)]
    sat = lambda t: 6.112 * np.exp(17.67 * t / (t + 243.5))
    use = (dp >= 0) & (dp < 120)
    e = np.where(use, sat(c - np.where(use, dp, 0)), sat(c) * rh / 100)
    T = c + 273.15
    if np.any(e >= p) or np.any(e < 0):
        return {"qc": "vapor"}
    g = 9.780327 * (
        1
        + 0.0053024 * np.sin(np.deg2rad(lat)) ** 2
        - 0.0000058 * np.sin(np.deg2rad(2 * lat)) ** 2
    )
    tv = T / (1 - 0.378 * e / p)
    dz = 287.05 / g * 0.5 * (tv[:-1] + tv[1:]) * np.log(p[:-1] / p[1:])
    if np.any((p[:-1] > 300) & (dz > 2000)):
        return {"qc": "gap"}
    nw = 22.1 * e / T + 373900 * e / T**2
    wet = 0.001 * 0.5 * (nw[1:] + nw[:-1]) * dz
    # Short signed height correction with surface refractivity held fixed.
    adj = 0.001 * (z0 - H) * nw[0]
    val = wet.sum() + adj
    if not (0 < val < 600):
        return {"qc": "range"}
    return dict(
        qc="pass",
        integral=val,
        top=p[-1],
        levels=len(p),
        height_corr=adj,
        fallback=int(absent),
        above3500=wet[z0 + np.cumsum(dz) - dz * 0.5 > 3500].sum(),
        surface_p=p[0],
        surface_z=z0,
    )


def main():
    sites = pd.read_csv(root / "sites.csv")
    merged = []
    for site in sites.itertuples():
        df = pd.read_csv(Path("data/data/2019") / (site.site + "_met"), parse_dates=[0])
        df.rename(columns={df.columns[0]: "time"}, inplace=True)
        i = df.groupby("time").cumcount()
        local = df[i == 0].set_index("time")
        assert (local.ELV == site.H).all() and local.index.is_unique
        assert (local.index.minute == 0).all() and (local.index.second == 0).all()
        assert np.allclose(local.ZWD + local.ZHD, local.ZTD, atol=0.001)
        assert local.ZWD.between(0, 600).all()
        out = pd.DataFrame(
            dict(
                local=local.ZWD,
                site=site.site,
                top_local=df.groupby("time").ELV.max(),
                cap=df.groupby("time").tail(1).set_index("time").ZWD,
            )
        )
        raw = list(parse(root / "noaa" / (site.site + ".txt")))
        heights = [
            a[0, 2] for _, _, a in raw if a.size and a[0, 0] == 1 and a[0, 2] > -500
        ]
        surface = df[i == 1].set_index("time")
        med = np.median(heights) if heights else np.nan
        rows = []
        for ts, dt, a in raw:
            if ts not in out.index:
                continue
            ref = med
            if (
                not heights
                and a.size
                and ts in surface.index
                and abs(surface.loc[ts, "PS"] - a[0, 1]) < 0.02
            ):
                ref = surface.loc[ts, "ELV"]
            rows.append(dict(time=ts, offset=dt, **integrate(a, site.H, site.lat, ref)))
        b = pd.DataFrame(rows).set_index("time")
        assert b.index.is_unique
        out = out.join(b)
        out["qc"] = out.qc.fillna("not_matched")
        merged.append(out.reset_index())
    df = pd.concat(merged, ignore_index=True).sort_values(["time", "site"])
    df["hour"] = df.time.to_numpy().astype("datetime64[h]").astype("int64")
    df.to_csv(root / "profiles.csv", index=False)
    print(pd.crosstab(df.site, df.qc))
    print(
        df.assign(diff=df.integral - df.local)
        .groupby("site")[["diff", "cap", "offset", "top", "above3500", "fallback"]]
        .mean()
        .round(2)
    )
    print((df.integral - df.local).describe(), df.offset.describe())


if __name__ == "__main__":
    main()
