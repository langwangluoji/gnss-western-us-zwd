"""A separate finite-column sensitivity following censoring of reported humidity."""

import sys
from pathlib import Path
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(X))
from transfer_setup import ROOT, dump, sha
from embargo import require_release
import soundings
from out_profiles import path_for
from verification import save_table
from reintegrate import wet, gravity

DIR = ROOT / "humidity"
REGISTER = HERE / "sensitivity_plan.json"
NAMES = ("dry", "half", "saturated")
RH = np.array([0.0, 0.50, 1.05])[:, None]


def pressure_data(a):
    if not a.size:
        return None
    _, p, z, c, rh, dp = a.T
    thermal = (p > 0) & (p < 1100) & (c > -110) & (c < 60)
    use = (dp >= 0) & (dp < 120)
    humidity = thermal & (use | ((rh >= 0) & (rh <= 105)))
    return p, z, c, rh, dp, thermal, humidity, use


def saturation(c):
    return 6.112 * np.exp(17.67 * c / (c + 243.5))


def layers(p, t, e, lat):
    """Trapezoids on the retained log-pressure levels, output in mm."""
    assert (np.diff(p) < 0).all() and (p > 0).all()
    tv = t / (1.0 - 0.378 * e / p)
    height = (
        (287.05 / gravity(lat))
        * 0.5
        * (tv[..., 1:] + tv[..., :-1])
        * np.log(p[:-1] / p[1:])
    )
    v = wet(t, e)
    delta = 0.5 * (v[..., 1:] + v[..., :-1]) * height
    return delta, height


def report(a):
    fields = pressure_data(a)
    if fields is None or not fields[6].any():
        return {}
    p, z, c, rh, dp, thermal, valid, use = fields
    k = np.flatnonzero(valid)[-1]
    return dict(
        pressure=p[k],
        temperature=c[k],
        reversal=bool(np.any(np.diff(p[valid]) > 0)),
        raw_levels=int(valid.sum()),
        thermal_top=p[thermal].min(),
        thermal_100=bool((p[thermal] == 100).any()),
    )


def scenario(a, site, alternative, region):
    """Cut complete eastern profiles at -40 C or use Japan's own last moisture datum."""
    if a.size == 0 or a[0, 0] != 1:
        return {"reason": "surface"}
    p, z, c, rh, dp, thermal, humidity, use = pressure_data(a)
    if not humidity[0] or humidity.sum() < 10:
        return {"reason": "humidity"}
    missing = z[0] < -500
    z0 = alternative if missing else z[0]
    if not np.isfinite(z0) or abs(site.H - z0) > 60:
        return {"reason": "height"}
    valid = humidity if region == "east" else thermal
    nodes = np.flatnonzero(valid & (p >= 100))
    if len(nodes) < 10 or (np.diff(p[nodes]) > 0).any():
        return {"reason": "ordering"}
    # Keep one level per pressure. Prefer reported humidity in a tie, then original order.
    if np.any(np.diff(p[nodes]) == 0):
        q = np.lexsort((nodes, ~humidity[nodes], -p[nodes]))
        nodes = nodes[q]
        nodes = nodes[np.r_[True, np.diff(p[nodes]) < 0]]
    if p[nodes[-1]] != 100:
        return {"reason": "pressure_100"}
    if region == "east":
        cold = nodes[c[nodes] <= -40]
        if not len(cold):
            return {"reason": "temperature"}
        join = cold[0]
    else:
        join = np.flatnonzero(humidity)[-1]
        if p[join] <= 100:
            return {"reason": "already_complete"}
    if not np.any(nodes == join) or c[join] > -38 or p[join] > 500 or p[join] <= 100:
        return {"reason": "join"}
    lower = nodes[(nodes <= join) & humidity[nodes]]
    upper = nodes[nodes >= join]
    if len(lower) < 10 or len(upper) < 2:
        return {"reason": "few_levels"}
    if np.max(c[upper]) > -30:
        return {"reason": "warm_upper"}
    assert lower[-1] == upper[0] and upper[-1] == nodes[-1]
    true = np.r_[lower, upper[1:]] if region == "east" else lower
    e = np.where(
        use[true],
        saturation(c[true] - np.where(use[true], dp[true], 0.0)),
        saturation(c[true]) * rh[true] / 100,
    )
    if (e >= p[true]).any() or (e < 0).any():
        return {"reason": "vapor"}
    temp = c[true] + 273.15
    ds, dz = layers(p[true], temp, e, site.lat)
    m = len(lower)
    if ((p[lower][:-1] > 300) & (dz[: m - 1] > 2000)).any():
        return {"reason": "gap_lower"}
    adjust = wet(temp[0], e[0]) * (z0 - site.H)
    subtotal = ds[: m - 1].sum() + adjust
    v = RH * saturation(c[upper])
    v[:, 0] = e[m - 1]
    values, gaps = layers(p[upper], c[upper] + 273.15, v, site.lat)
    if (gaps > 3000).any() or (gaps[:, p[upper[:-1]] > 300] > 2000).any():
        return {"reason": "gap_upper"}
    estimates = subtotal + values.sum(1)
    if estimates[0] <= 0 or estimates[-1] >= 600:
        return {"reason": "range"}
    assert np.all(np.diff(estimates) >= 0)
    result = dict(
        reason="pass",
        fallback=int(missing),
        known=int(not missing),
        p_join=p[join],
        t_join=c[join],
        subtotal=subtotal,
        **dict(zip(NAMES, estimates)),
    )
    if region == "east":
        result["to100"] = float(ds.sum() + adjust)
        result["inside"] = int(
            estimates[0] - 1e-6 <= result["to100"] <= estimates[2] + 1e-6
        )
    return result


def work(task):
    require_release()
    site, expected, first = task
    st = site.station
    assert sha(path_for(st)) == expected
    soundings.archive = path_for
    records = list(soundings.raw(st, first, 2026))
    heights = {}
    for y in range(first, 2027):
        keep = [
            a[0, 2]
            for t, off, lat, lon, a in records
            if t.year == y and a.size and a[0, 0] == 1 and abs(a[0, 2] - site.H) <= 60
        ]
        heights[y] = np.median(keep) if keep else site.H
    out = []
    for t, off, lat, lon, a in records:
        km = 111.0 * np.hypot(
            lat - site.lat, (lon - site.lon) * np.cos(np.deg2rad(site.lat))
        )
        diagnostics = report(a)
        estimate = (
            scenario(a, site, heights[t.year], site.region)
            if km <= 10.0
            else {"reason": "relocation"}
        )
        out.append(dict(station=st, nominal=t, **diagnostics, **estimate))
    return pd.DataFrame(out)


def truth(label):
    p = ROOT / "observed_sondes" / (label + ".csv")
    assert (
        sha(p)
        == json.loads((X / "evidence/profile_receipt.json").read_bytes())[label][
            "sha256"
        ]
    )
    return pd.read_csv(p, parse_dates=["nominal", "release"])


def extraction(region, workers):
    require_release()
    assert region in ("east", "japan")
    if region == "japan":
        validate_east()
    DIR.mkdir(exist_ok=True, parents=True)
    base = truth("igra")
    base = base.loc[
        base.region.eq(region),
        ["region", "station", "nominal", "release", "minutes", "km", "qc", "integral"],
    ]
    files = pd.read_csv(X / "igra_sources.csv").set_index("station")
    sites = pd.read_csv(X / "sonde_geometry.csv")
    todo = [
        (
            s,
            files.loc[s.station, "sha256"],
            base.loc[base.station == s.station, "nominal"].min().year,
        )
        for _, s in sites[sites.region == region].iterrows()
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for result in pool.map(work, todo):
            rows.append(result)
            print(
                result.station.iloc[0],
                len(result),
                int(result.reason.eq("pass").sum()),
                flush=True,
            )
    full = pd.concat(rows, ignore_index=True)
    assert len(full) == len(base)
    d = base.merge(full, how="left", on=["station", "nominal"], validate="one_to_one")
    assert not d.reason.isna().any()
    d["year"] = d.nominal.dt.year
    status = d.groupby(["station", "year", "qc", "reason"]).size().reset_index(name="n")
    save_table(status, region + "_support", HERE)
    items = []
    for (st, yr), v in d.groupby(["station", "year"]):
        z = v[v.qc == "top"]
        items.append(
            dict(
                station=st,
                year=yr,
                profiles=len(v),
                original=v.qc.eq("pass").sum(),
                top_fail=len(z),
                reversal=z.reversal.eq(True).sum(),
                last_over200=z.pressure.gt(200).sum(),
                last_40_1=np.isclose(z.temperature, -40.1).sum(),
                last_cold=z.temperature.le(-38).sum(),
                reported_100=z.thermal_100.eq(True).sum(),
                median_pressure=z.pressure.median(),
                median_temperature=z.temperature.median(),
                qualified=v.reason.eq("pass").sum(),
            )
        )
    save_table(pd.DataFrame(items), region + "_tops", HERE)
    out = DIR / (region + ".csv")
    d.to_csv(out, index=False)
    rec = dict(
        parser=sha(Path(__file__)), plan=sha(REGISTER), table=sha(out), records=len(d)
    )
    if region == "east":
        common = d.loc[d.reason.eq("pass") & d.qc.eq("pass")].copy()
        assert len(common) > 1000
        delta = common.integral - common.to100
        rec.update(
            identical_nodes=int(len(common)),
            tube_hit=float(common.inside.mean()),
            above_100_mean=float(delta.mean()),
            above_100_median=float(delta.median()),
            above_100_p95=float(delta.quantile(0.95)),
            above_100_negative=int(delta.lt(-1.0e-5).sum()),
        )
        for k in ["subtotal", *NAMES]:
            e = common[k] - common.to100
            rec[k] = dict(
                bias=float(e.mean()),
                mae=float(e.abs().mean()),
                rmse=float(np.sqrt((e * e).mean())),
            )
        rec["median_width"] = float((common.saturated - common.dry).median())
        rec["passed"] = bool(rec["tube_hit"] >= 0.999)
    dump(rec, HERE / (region + "_receipt.json"))
    print(rec)


def validate_east():
    d = json.loads((HERE / "east_receipt.json").read_bytes())
    assert d["table"] == sha(DIR / "east.csv") and d["plan"] == sha(REGISTER)
    assert d["parser"] == sha(Path(__file__)) and d["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("region", choices=["east", "japan"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    extraction(a.region, a.workers)
