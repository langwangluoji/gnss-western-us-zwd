"""Same site, same nominal verification hour, equal site/layout/seed weight."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch import root

here = Path(__file__).resolve().parent
cfg = json.loads((here / "protocol.json").read_bytes())


def save(name, rows):
    pd.DataFrame(rows).to_csv(here / (name + ".csv"), index=False, float_format="%.6f")


def read():
    a = pd.read_csv(root / "profiles.csv", parse_dates=["time"])
    sites = pd.read_csv(root / "sites.csv").set_index("site")
    s = sites.index.get_indexer(a.site)
    assert (s >= 0).all() and not a.duplicated(["hour", "site"]).any()
    qry = np.load(root / "query.npz")
    v = a.hour.to_numpy()[:, None] - np.arange(7)
    idx = np.searchsorted(qry["times"], v)
    np.testing.assert_array_equal(qry["times"][idx], v)
    pred = {}
    for arm in ["control", "cut", "graph", "joint", "base", "kriging"]:
        ps = []
        near = []
        persist = []
        for seed in cfg["seeds"]:
            for key in cfg["layouts"]:
                file = "kriging" if arm == "kriging" else f"{arm}_{seed}"
                with np.load(root / f"{file}_{key}.npz") as f:
                    np.testing.assert_array_equal(f["times"], qry["times"])
                    if arm == "kriging":
                        ps.append(f["p"][idx, s[:, None]])
                        near.append(f["near"][idx, s[:, None]])
                    else:
                        np.testing.assert_array_equal(f["q"], qry["q"])
                        p = f["p"].astype(float)
                        ps.append(p[idx, s[:, None], np.arange(7)])
                        if arm == "control":
                            persist.append(p[idx, s[:, None], 0])
                            for h in range(1, 7):
                                u = p[idx[:, h], s, h - 1]
                                w = np.clip(-a.offset.to_numpy() / 60, 0, 1)
                                interp = u * w + ps[-1][:, h] * (1 - w)
                                pred.setdefault("lag" + str(h), []).append(interp)
        pred[arm] = np.stack(ps)
        if persist:
            pred["persist"] = np.stack(persist)
    return a, sites, s, pred, np.stack(near)


def rms(e, axis=1):
    return np.sqrt(np.mean(e * e, axis=axis))


def summary(e, s):
    return np.mean([rms(e[:, s == k]) for k in np.unique(s)], axis=(0, 1))


def bootstrap(e, s, w):
    # w is a shared bootstrap count matrix indexed by draw and calendar block.
    all_rmse = []
    for k in np.unique(s):
        keep = s == k
        x = e[:, keep, :]
        block = weeks[keep]
        design = np.eye(w.shape[1])[block]
        sums = design.T @ (x**2).transpose(1, 0, 2).reshape(len(block), -1)
        counts = w @ design.sum(0)
        mse = (w @ sums) / np.where(counts > 0, counts, np.nan)[:, None]
        all_rmse.append(np.sqrt(mse).reshape(len(w), 6, -1).mean(1))
    return np.mean(all_rmse, axis=0)


def diagnostics(e):
    return dict(
        micro=rms(e).mean(),
        bias=e.mean(),
        mae=np.abs(e).mean(),
        p90=np.quantile(abs(e), 0.90, axis=1).mean(),
        p95=np.quantile(abs(e), 0.95, axis=1).mean(),
    )


def differences(a):
    pairs = a.reset_index().merge(a.reset_index(), on="hour")
    pairs = pairs[pairs.index_x < pairs.index_y]
    yield "spatial", pairs.index_x.values, pairs.index_y.values
    for lag in (1, 12):
        x = a[["site", "hour"]].reset_index()
        y = x.copy()
        y.hour = y.hour + lag
        m = x.merge(y, on=["site", "hour"])
        yield str(lag) + "h", m.index_x.values, m.index_y.values


if __name__ == "__main__":
    a, sites, s, pred, near = read()
    good = np.isfinite(pred["kriging"]).all((0, 2))
    assert np.array_equal(good, np.isfinite(near).all((0, 2)))
    ok = a.integral.notna().to_numpy()
    regular = a.groupby("site").hour.transform("size").to_numpy() >= 500
    scopes = {
        "all": np.ones(len(a), bool),
        "paired": good,
        "regular": good & regular,
        "local_qc": ok & good,
        "igra": ok & good,
        "igra_regular": ok & good & regular,
        "igra_measured_height": ok & good & (a.fallback.values == 0),
    }
    rows = []
    pairs = []
    station = []
    differences_rows = []
    strata = []
    time_rows = []
    rng = np.random.default_rng(20261224)
    W = np.vstack([np.ones(53), rng.multinomial(53, np.full(53, 1 / 53), size=2000)])
    for name, keep in scopes.items():
        z = a.integral if name.startswith("igra") else a.local
        y = z.to_numpy()[keep]
        weeks = (a.time.dt.dayofyear.to_numpy()[keep] - 1) // 7
        si = s[keep]
        draws = {}
        for arm, p in pred.items():
            if arm.startswith("lag") or (name == "all" and arm == "kriging"):
                continue
            e = p[:, keep] - y[None, :, None]
            assert np.isfinite(e).all()
            macro = summary(e, si)
            for h in range(7):
                rows.append(
                    dict(
                        sample=name,
                        arm=arm,
                        h=h,
                        n=len(y),
                        stations=len(np.unique(si)),
                        macro=macro[h],
                        **diagnostics(e[:, :, h]),
                    )
                )
            if name in ["paired", "regular", "igra", "igra_regular"]:
                boot = bootstrap(e, si, W)
                np.testing.assert_allclose(boot[0], macro)
                draws[arm] = np.c_[boot, boot[:, 1:].mean(1)]
            if name in ["paired", "igra"]:
                for k in np.unique(si):
                    ix = si == k
                    for h in [0, 6]:
                        station.append(
                            dict(
                                sample=name,
                                arm=arm,
                                site=sites.index[k],
                                h=h,
                                n=ix.sum(),
                                near_km=near[:, keep, h][:, ix].mean(),
                                **diagnostics(e[:, ix, h]),
                            )
                        )
            if name == "paired":
                for kind, i, j in differences(a.loc[keep].reset_index(drop=True)):
                    for h in [0, 6]:
                        d = e[:, i, h] - e[:, j, h]
                        differences_rows.append(
                            dict(
                                arm=arm,
                                kind=kind,
                                h=h,
                                n=len(i),
                                rmse=rms(d).mean() if len(i) else np.nan,
                            )
                        )
        if draws:
            for l, r in [
                ("control", "kriging"),
                ("control", "persist"),
                ("control", "base"),
                ("joint", "base"),
                ("joint", "graph"),
                ("control", "joint"),
                ("cut", "control"),
            ]:
                diff = draws[l] - draws[r]
                for h in [0, 1, 6, 7]:
                    if h == 0 and r == "persist":
                        continue
                    b = diff[1:, h]
                    lo, hi = np.nanquantile(b, [0.025, 0.975])
                    pairs.append(
                        dict(
                            sample=name,
                            arm=l,
                            ref=r,
                            h="mean1_6" if h == 7 else str(h),
                            delta=diff[0, h],
                            lo=lo,
                            hi=hi,
                            draws=np.isfinite(b).sum(),
                        )
                    )
    for h in range(1, 7):
        for sample, mask, z in [
            ("local", good, a.local),
            ("igra", ok & good, a.integral),
        ]:
            m = mask & a.offset.between(-60, 0).to_numpy()
            weeks = (a.time.dt.dayofyear.to_numpy()[m] - 1) // 7
            err = pred["control"][:, m, h] - z.values[m]
            shift = np.stack(pred["lag" + str(h)])[:, m] - z.values[m]
            pers = pred["persist"][:, m, h] - z.values[m]
            delta = bootstrap(shift[..., None], s[m], W) - bootstrap(
                pers[..., None], s[m], W
            )
            lo, hi = np.nanquantile(delta[1:], [0.025, 0.975])
            time_rows.append(
                dict(
                    sample=sample,
                    issue_before_nominal=h,
                    n=m.sum(),
                    nominal=summary(err, s[m]),
                    release=summary(shift, s[m]),
                    median_offset=a.offset[m].median(),
                    persistence=summary(pers, s[m]),
                    delta=delta[0, 0],
                    lo=lo,
                    hi=hi,
                )
            )
    for h in [0, 6]:
        for kind, groups in [
            ("month", a.time.dt.month.to_numpy()),
            ("hour", a.time.dt.hour.to_numpy()),
            ("H_m", np.where(sites.H.values[s] < 500, "<500", ">=500")),
            ("relief_m", np.where(sites.relief_m.values[s] < 300, "<300", ">=300")),
            (
                "ZWD_mm",
                np.select([a.local < 70, a.local < 140], ["<70", "70-140"], ">=140"),
            ),
        ]:
            for val in np.unique(groups):
                mask = good & (groups == val)
                if not mask.any():
                    continue
                for arm in ["control", "kriging"]:
                    e = pred[arm][:, mask, h] - a.local.values[mask]
                    strata.append(
                        dict(
                            kind=kind,
                            value=val,
                            h=h,
                            arm=arm,
                            n=mask.sum(),
                            **diagnostics(e),
                        )
                    )
        for l, u in [(-np.inf, 70), (70, 140), (140, np.inf)]:
            x = pred["control"][:, :, h]
            mask = good[None, :] & (x >= l) & (x < u)
            err = (x - a.local.values)[mask]
            strata.append(
                dict(
                    kind="prediction_mm_pooled",
                    value=l,
                    h=h,
                    arm="control",
                    n=mask.sum(),
                    **diagnostics(err[None]),
                )
            )
        for l, u in [(0, 25), (25, 75), (75, 1e5)]:
            mask = good[None, :] & (near[:, :, h] >= l) & (near[:, :, h] < u)
            for arm in ["control", "kriging", "cut"]:
                e = (pred[arm][:, :, h] - a.local.values)[mask]
                strata.append(
                    dict(
                        kind="nearest_km_pooled",
                        value=l,
                        h=h,
                        arm=arm,
                        n=mask.sum() // 2,
                        **diagnostics(e[None]),
                    )
                )
    audit = []
    for k, site in enumerate(sites.index):
        f = a[s == k]
        d = f.integral - f.local
        audit.append(
            dict(
                site=site,
                **sites.iloc[k].to_dict(),
                n=len(f),
                pass_n=d.count(),
                missing_top=(f.qc == "top").sum(),
                gap=(f.qc == "gap").sum(),
                fallback=f.fallback.sum(),
                median_release_min=f.offset.median(),
                max_elv=f.top_local.max(),
                mean_cap=f.cap.mean(),
                delta=d.mean(),
                rms=np.sqrt((d * d).mean()),
                median_abs=d.abs().median(),
                p95_abs=d.abs().quantile(0.95),
                above10=(d.abs() > 10).sum(),
            )
        )
    for name, table in [
        ("scores", rows),
        ("paired", pairs),
        ("stations", station),
        ("timing", time_rows),
        ("profiles", audit),
        ("strata", strata),
        ("differences", differences_rows),
    ]:
        save(name, table)
    print(
        pd.DataFrame(rows)
        .query("sample in ['paired','igra'] and h in [0,6]")
        .round(3)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(pairs)
        .query("sample=='paired' and h in ['0','6']")
        .round(3)
        .to_string(index=False)
    )
    # User-facing local table, preserve per-layout and per-seed predictions separately in NPZ.
    local = a.copy()
    local["paired"] = good
    for arm in ["control", "kriging", "base", "joint", "graph", "cut", "persist"]:
        for h in range(7):
            local[f"{arm}_mean_h{h}"] = pred[arm][:, :, h].mean(0)
    local.to_csv(
        root / "sonde19_matches.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )
