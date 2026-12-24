"""Matched 2017–2025 versus partial-2026 differences, with common dates and sites."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import numpy as np
import pandas as pd
from stable_design import REGIONS, Y, YEAR, SCORES, STORE, digest, write, table
from stable_issue import BASES, annual, early_only
from crossfit import data, YEARS
from verify_stable import load_panel, daily
from observations import truth
from networks import integrity, checksum

sys.path.insert(0, str(Y / "anomalies"))
from difference import BANDS, matched, match_lag
from check_pairs import verify, save

METHODS = (*BASES, *("short_" + k for k in BASES))
AGG = ["target_sq", "model_sq", "cross", "forecast_sq", "zero_rmse", "rmse"]
KEY = ["lag", "support", "endpoint", "model"]


def historic(reg, year, known):
    base = data(reg, 2017, "query")
    h = data(reg, year, "query")
    assert "obs" not in h
    c, _ = annual({k: h[k] for k in ("S", "T", "M")}, reg, year, base)
    p = {k: daily(c[k]).astype("f4") for k in BASES}
    for k in BASES:
        p["short_" + k] = early_only(p[k], h["early"])
    assert known.season == checksum(p["S"]) and known.short == checksum(p["short_S"])
    obs = truth(reg, year).astype(float)
    assert obs.shape == c["S"].shape
    return dict(obs=daily(obs), n=np.isfinite(obs).sum(0), p=p, names=h["stations"])


def align(past, present, yr, lag):
    i, j = matched(yr, YEAR)
    keep = j < len(present["obs"])
    i, j = i[keep], j[keep]
    a, b = match_lag(i, j, lag)
    assert len(a) > 0
    site = (past["n"] >= 180) & (present["n"] >= 180)
    if "names" in present:
        assert np.array_equal(past["names"], present["names"])

    def change(x, y):
        delta = np.subtract(y[j], x[i], dtype=np.float64, order="C") / np.sqrt(2.0)
        return delta[a] if lag == 0 else (delta[b] - delta[a]) / np.sqrt(2.0)

    y = change(past["obs"], present["obs"])
    good = np.isfinite(y) & site[None, :, None]
    z = {k: change(past["p"][k], present["p"][k]) for k in METHODS}
    assert not np.any(z["R"])
    assert all(np.array_equal(z["short_" + k][..., 7:], z[k][..., 7:]) for k in BASES)
    return good, y, z


def aggregate(mask, y, z, band):
    lo, hi = BANDS[band]
    h = slice(lo - 1, hi)
    used = mask[..., h]
    n = used.sum(2)

    def avg(x):
        return np.sum(x[..., h], axis=2, dtype=float, where=used) / np.maximum(1, n)

    yy = avg(y)
    pp = {k: avg(v) for k, v in z.items()}
    rows = []
    for support, cond in [
        ("standard", 5 * n >= 4 * (hi - lo + 1)),
        ("complete", n == hi - lo + 1),
    ]:
        cnt = cond.sum(0)
        site = cnt >= 30
        meta = dict(
            endpoint=band,
            support=support,
            sites=int(site.sum()),
            cases=int(cnt[site].sum()),
        )

        def stat(x, root=False):
            if not np.any(site):
                return np.nan
            s = x.sum(0, where=cond, dtype=float)[site] / cnt[site]
            return float((np.sqrt(s) if root else s).mean())

        zsq = stat(yy**2)
        zrms = stat(yy**2, True)
        for key, v in pp.items():
            err = (yy - v) ** 2
            rows.append(
                dict(
                    **meta,
                    model=key,
                    target_sq=zsq,
                    zero_rmse=zrms,
                    model_sq=stat(err),
                    rmse=stat(err, True),
                    cross=stat(yy * v),
                    forecast_sq=stat(v**2),
                )
            )
    return rows


def metrics(d):
    out = d.copy()

    def ratio(x, y):
        return x / y.where(y > 0)

    out["vs_zero"] = 1 - ratio(d.model_sq, d.target_sq)
    out["gain_zero"] = d.zero_rmse - d.rmse
    out["gain_sq"] = d.target_sq - d.model_sq
    out["fraction_s"] = 1 - ratio(d.model_sq, d.s_sq)
    out["gain_s"] = d.s_rmse - d.rmse
    out["cosine"] = ratio(d.cross, np.sqrt(d.forecast_sq * d.target_sq))
    np.testing.assert_allclose(
        out.gain_sq, 2 * d.cross - d.forecast_sq, equal_nan=True, rtol=1e-9, atol=2e-8
    )
    r = out[(out.model == "R") & out.target_sq.notna()]
    assert not np.any(r.gain_zero) and np.max(abs(r.gain_sq)) == 0
    return out


def evaluate(reg):
    from spatial_release import released
    from stable_design import frame

    released()
    verify()
    p = load_panel(reg)
    fresh = dict(
        obs=p.obs,
        n=p.nobs,
        p=p.issued,
        names=frame(reg, "target").station.to_numpy("U4"),
    )
    prev = integrity().set_index(["study", "region", "year"])
    output = []
    for y in YEARS:
        a = historic(reg, y, prev.loc[("transfer", reg, y)])
        for lag in (0, 90):
            mask, dy, z = align(a, fresh, y, lag)
            for band in BANDS:
                item = aggregate(mask, dy, z, band)
                output.extend(
                    [dict(region=reg, year=y, lag=lag, **row) for row in item]
                )
            del mask, dy, z
        print(reg, y, flush=True)
    t = pd.DataFrame(output)
    cols = ["region", "year", *KEY[:-1]]
    t = t.merge(
        t[t.model == "S"][cols + ["model_sq", "rmse"]].rename(
            columns={"model_sq": "s_sq", "rmse": "s_rmse"}
        ),
        on=cols,
        validate="many_to_one",
        how="left",
    )
    assert len(t) == 9 * 2 * 2 * len(METHODS) * len(BANDS)
    return t


def report(t, groups):
    cols = [*groups, *KEY]
    v = t.groupby(cols)
    values = v[[*AGG, "s_sq", "s_rmse"]].mean()
    sizes = v.agg(
        station_pairs=("sites", "sum"),
        cases=("cases", "sum"),
        blocks=("model_sq", "count"),
    )
    return metrics(values.join(sizes).reset_index())


def main(workers):
    from spatial_release import released

    revision = released()
    with ProcessPoolExecutor(workers) as pool:
        t = pd.concat(list(pool.map(evaluate, REGIONS)), ignore_index=True)
    assert not t.duplicated(["region", "year", *KEY]).any()
    known = metrics(t)
    a = report(t, ["region"])
    # All three regions contribute to each year to form a balanced period average.
    groups = t.groupby(["year", *KEY], as_index=False).agg(
        n=("model_sq", "count"),
        sites=("sites", "sum"),
        cases=("cases", "sum"),
        **{k: (k, "mean") for k in [*AGG, "s_sq", "s_rmse"]},
    )
    valid = groups[groups.n == len(REGIONS)].copy()
    yearly = metrics(valid)
    overall = report(valid, [])
    assert (overall.blocks > 0).all()
    local = STORE / "results"
    local.mkdir(exist_ok=True, parents=True)
    h = save(known, local / "all_changes.csv.gz")
    files = {
        k: table(SCORES / (k + ".csv"), fr)
        for k, fr in [
            ("change_region", a),
            ("change_pair", yearly),
            ("change_average", overall),
        ]
    }
    write(
        SCORES / "difference_summary.json",
        dict(
            revision=revision,
            local=h,
            files=files,
            entries=len(known),
            empty=int((known.sites == 0).sum()),
            convention="2026 minus earlier year scaled by sqrt(2). Second contrasts use a further sqrt(2).",
            retrospective="For all earlier years B uses reference-only coefficients fitted to 2017–25.",
        ),
    )
    u = overall[
        (overall.model.isin(("S", "short_S", "R", "short_R", "B", "short_B")))
        & (overall.lag == 0)
        & (overall.support == "standard")
        & (overall.endpoint.isin(("D1-30", "D1-90", "D31-90")))
    ]
    print(
        u[["endpoint", "model", "zero_rmse", "rmse", "vs_zero", "gain_s"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    main(ap.parse_args().workers)
