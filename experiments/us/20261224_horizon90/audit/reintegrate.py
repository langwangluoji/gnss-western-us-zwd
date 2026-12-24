"""Evaluate the physical meaning of finite-height columns against joined pressure layers."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from daily import OUT, sha
from soundings import LOCAL, raw
from verification import save_table

TOL = 0.0200001
CACHE = OUT / "column_checks"
COLS = ["ELV", "TS", "PS", "WPS"]


def wet(t, e):
    return (22.1 * e / t + 373900.0 * e / t**2) / 1000.0


def gravity(lat):
    phi = np.deg2rad(lat)
    return 9.780327 * (
        1 + 0.0053024 * np.sin(phi) ** 2 - 0.0000058 * np.sin(2 * phi) ** 2
    )


def layer_data(a, lat):
    """Input has already passed the IGRA QC of profiles19.integrate."""
    _, p, z, c, rh, dp = a.T
    use = (dp >= 0) & (dp < 120)
    valid = (
        (p > 0) & (p < 1100) & (c > -110) & (c < 60) & (use | ((rh >= 0) & (rh <= 105)))
    )
    p, c, rh, dp, use = [v[valid] for v in (p, c, rh, dp, use)]
    assert not (np.diff(p) > 0).any() and p[-1] <= 200.0
    take = np.r_[True, np.diff(p) < 0]
    p, c, rh, dp, use = [v[take] for v in (p, c, rh, dp, use)]

    def sat(t):
        return 6.112 * np.exp(17.67 * t / (t + 243.5))

    td = c - np.where(use, dp, 0.0)
    e = np.where(use, sat(td), sat(c) * rh * 0.01)
    t = c + 273.15
    tv = t / (1 - 0.378 * e / p)
    dz = (287.05 / gravity(lat)) * 0.5 * (tv[:-1] + tv[1:]) * np.log(p[:-1] / p[1:])
    v = wet(t, e)
    dw = 0.5 * (v[:-1] + v[1:]) * dz
    return p, t, e, dw


def lower(x, lat, surface_row=False):
    """Local file columns are height, temperature, pressure and partial pressure only."""
    if len(x) < 3:
        return "short", None
    if not np.isfinite(x).all():
        return "missing", None
    h, t, p, e = x.T
    if ((t < 150) | (t > 355) | (p <= 0) | (p > 1100) | (e < 0) | (e >= p)).any():
        return "range", None
    if np.any(np.diff(h[1:]) < 0) or np.any(np.diff(p[1:]) > 0):
        return "ordering", None
    if not surface_row and abs(h[0] - h[1]) > 60:
        return "height", None
    ref = wet(t, e)
    dz = np.diff(h)
    tv = t[:-1] / (1.0 - 0.378 * e[:-1] / ((p[:-1] + p[1:]) * 0.5))
    heq = 287.05 / gravity(lat) * tv * np.log(p[:-1] / p[1:])
    if not surface_row:
        heq[0] = dz[0]
    return "pass", dict(
        partial=float(ref[:-1] @ dz),
        trap=float(0.5 * (ref[:-1] + ref[1:]) @ dz),
        logp=float(ref[:-1] @ heq),
    )


def join_profile(x, lat, p, t, e, dw, surface_z=np.nan):
    surface_row = bool(
        len(x) >= 3
        and abs(x[0, 0] - surface_z) <= 0.51
        and abs(x[0, 2] - p[0]) <= TOL
        and x[1, 0] > x[0, 0]
        and x[1, 2] < x[0, 2]
    )
    status, lo = lower(x, lat, surface_row)
    if status != "pass":
        return dict(status=status), None
    j = int(np.argmin(np.abs(p - x[-1, 2])))
    if abs(p[j] - x[-1, 2]) > TOL or j == len(p) - 1:
        return dict(status="top_pressure"), None
    tail = dw[j:].sum()
    assert tail >= 0
    start = 0 if surface_row else 1
    out = dict(
        status="pass",
        surface_row=int(surface_row),
        first60=int(abs(x[0, 0] - x[1, 0]) <= 60),
        top_height=x[-1, 0],
        top_pressure=x[-1, 2],
        upper=tail,
        **lo,
        joined=lo["partial"] + tail,
        joined_trap=lo["trap"] + tail,
        joined_logp=lo["logp"] + tail,
        levels=len(x) - start - 1,
    )
    pos = np.argmin(np.abs(x[start:, 2, None] - p[None, :]), axis=1)
    match = np.abs(x[start:, 2] - p[pos]) <= TOL
    interval = (
        match[1:] & match[:-1] & (np.diff(pos) == 1) & (np.diff(x[start:, 0]) > 0)
    )
    out["comparable"] = int(interval.sum())
    if not interval.any():
        return out, None
    q = pos[:-1][interval]

    def mismatch(u, v):
        return np.column_stack([u - v[q], u - 0.5 * (v[q] + v[q + 1]), u - v[q + 1]])

    m = np.column_stack(
        (mismatch(x[start:-1, 1][interval], t), mismatch(x[start:-1, 3][interval], e))
    )
    return out, m


def compare_one(st, lat, files, records, reader):
    """Ground ZWD remains outside the integral. Hash supplied files before parsing."""
    available = {}
    for yr, file, expected in files:
        assert sha(file) == expected
        data = pd.read_csv(file, usecols=[0, 5, 6, 7, 8], parse_dates=[0])
        values = data[COLS].to_numpy(dtype="f8")
        keys = data.iloc[:, 0]
        cut = np.r_[np.flatnonzero(~keys.duplicated().values), len(keys)]
        for a, b in zip(cut[:-1], cut[1:]):
            assert keys.iloc[a] == keys.iloc[b - 1]
            available[keys.iloc[a]] = values[a:b]
    checked = records.set_index("nominal")
    assert checked.index.is_unique
    results = []
    layers = []
    for timestamp, _, _, _, a in reader:
        if timestamp not in checked.index or timestamp not in available:
            continue
        row = checked.loc[timestamp]
        p, t, e, dw = layer_data(a, lat)
        # Independent algebraic check against the complete integration, not an input.
        np.testing.assert_allclose(
            dw.sum() + row.height_corr, row.integral, rtol=0, atol=1.0e-6
        )
        entry, errors = join_profile(
            available[timestamp], lat, p, t, e, dw, row.surface_z
        )
        entry.update(station=st, nominal=timestamp, year=timestamp.year)
        results.append(entry)
        if errors is not None:
            layers.append(
                np.column_stack([np.full(len(errors), timestamp.year), errors])
            )
    assert len(results) == len(checked)
    return pd.DataFrame(results), pd.DataFrame(
        np.vstack(layers) if layers else np.empty((0, 7)),
        columns=["year", "t_lo", "t_mean", "t_hi", "e_lo", "e_mean", "e_hi"],
    ).assign(station=st)


def task(info):
    st, lat, ledger, records = info
    files = [(k, LOCAL / str(k) / (st + "_met"), h) for k, h in ledger]
    return compare_one(st, lat, files, records, raw(st, 2014, 2019))


def summary(d, values):
    out = []
    for method in values:
        v = d[method] - d.ZWD
        out.append(
            dict(
                method=method,
                n=len(v),
                mean=v.mean(),
                median=v.median(),
                mad_abs=v.abs().median(),
                mae=v.abs().mean(),
                rmse=np.sqrt((v * v).mean()),
                q95=v.abs().quantile(0.95),
                over10=int((v.abs() > 10).sum()),
            )
        )
    return pd.DataFrame(out)


def summarize(d, errs, dest):
    matched = d[d.status == "pass"]
    assert (
        np.isfinite(
            matched[
                ["partial", "joined", "joined_trap", "joined_logp", "integral", "ZWD"]
            ]
        )
        .all()
        .all()
    )
    columns = [
        "partial",
        "trap",
        "logp",
        "joined",
        "joined_trap",
        "joined_logp",
        "integral",
    ]
    groups = [("all", matched), ("height_known", matched[matched.fallback.eq(0)])]
    groups.append(("first_step_le_60m", matched[matched.first60.eq(1)]))
    groups.append(("first_step_gt_60m", matched[matched.first60.eq(0)]))
    groups.extend(matched.groupby("station"))
    out = pd.concat(
        [summary(g, columns).assign(group=k) for k, g in groups], ignore_index=True
    )
    save_table(out, "column_closure", dest)
    profile = (
        matched.groupby("station")
        .agg(
            accepted=("status", "size"),
            surface_first=("surface_row", "sum"),
            first60=("first60", "sum"),
            median_top_m=("top_height", "median"),
            top_hpa=("top_pressure", "median"),
            mean_upper_mm=("upper", "mean"),
            total_layers=("levels", "sum"),
            exact_layers=("comparable", "sum"),
        )
        .reset_index()
    )
    save_table(profile, "column_details", dest)
    stats = []
    for key, m in [("all", errs), *list(errs.groupby("station"))]:
        for name in ["t", "e"]:
            a = m[[name + "_lo", name + "_mean", name + "_hi"]].to_numpy()
            stats.append(
                dict(
                    station=key,
                    quantity=name,
                    n=len(a),
                    median_lower=np.median(abs(a[:, 0])),
                    median_mean=np.median(abs(a[:, 1])),
                    median_upper=np.median(abs(a[:, 2])),
                    median_signed_mean=np.median(a[:, 1]),
                    mean_better=np.mean(abs(a[:, 1]) < abs(a[:, 0])),
                    q95_mean=np.quantile(abs(a[:, 1]), 0.95),
                )
            )
    save_table(pd.DataFrame(stats), "layer_semantics", dest)
    print(out.query("group=='all'").round(5).to_string(index=False))
    print(pd.DataFrame(stats).iloc[:2].round(5).to_string(index=False))


def run():
    from freeze import require_seal

    require_seal()
    CACHE.mkdir(parents=True, exist_ok=True)
    local = pd.read_csv(
        OUT / "soundings/local_profiles.csv", parse_dates=["nominal", "release"]
    )
    keep = local.ZWD.notna() & (local.qc == "pass") & local.same_surface.eq(True)
    local = local[keep].copy()
    sites = pd.read_csv(HERE.parent / "sonde_sites.csv").set_index("station")
    archive = pd.read_csv(HERE.parent / "local_input.csv")
    jobs = []
    for st, g in local.groupby("station"):
        files = archive[archive.station == st]
        jobs.append((st, sites.loc[st, "lat"], list(zip(files.year, files.sha256)), g))
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(task, jobs))
    cols, levels = [pd.concat(v, ignore_index=True) for v in zip(*parts)]
    a = cols.merge(
        local,
        on=["station", "nominal"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_archive"),
    )
    assert len(a) == len(local)
    print(pd.crosstab(a.station, a.status).to_string())
    save_table(
        a.groupby(["station", "year", "status"]).size().reset_index(name="n"),
        "join_qc",
        HERE,
    )
    a.to_csv(CACHE / "matched.csv", index=False)
    levels.to_csv(CACHE / "layer_comparison.csv", index=False)
    summarize(a, levels, HERE)


def verify():
    from freeze import require_seal
    from local_pair import daily_pair, score

    require_seal()
    a = pd.read_csv(CACHE / "matched.csv", parse_dates=["nominal", "release"])
    a = a[a.status == "pass"].copy()
    results = []
    for key in ["joined", "joined_logp", "joined_trap", "integral", "partial"]:
        pair = daily_pair(a.assign(integral=a[key])).copy()
        pair = pair[pair.date.dt.year.between(2014, 2019)]
        manifest = json.loads((HERE.parent / "local_archive.json").read_bytes())
        for m in manifest["files"]:
            z, _ = score(pair, m, "launch")
            use = z[z.source == "igra"].copy()
            results.append(use.assign(source=key))
            if key == "joined":
                results.append(z[z.source == "local"].copy())
    t = pd.concat(results)
    t = (
        t.groupby(["source", "year", "model", "endpoint"])[
            ["rmse", "mae", "bias", "records", "sites"]
        ]
        .mean()
        .reset_index()
    )
    save_table(t, "column_scores", HERE)
    u = (
        t[t.year >= 2017]
        .groupby(["source", "model", "endpoint"])[["rmse", "mae", "bias"]]
        .mean()
    )
    print(
        u.query("model=='split'")
        .reset_index()
        .pivot(index="source", columns="endpoint", values="rmse")[
            ["D1", "D1-30", "D1-90", "D31-90"]
        ]
        .round(3)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["integrate", "verify"])
    args = p.parse_args()
    run() if args.step == "integrate" else verify()
