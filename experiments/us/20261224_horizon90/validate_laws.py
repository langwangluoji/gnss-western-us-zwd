"""Score every nominal level and window on complete support, and simultaneous paths."""

import time
import numpy as np
import pandas as pd
from compare import windows
from diagnostics import weighted
from probability import LEVELS, independent_sd, intervals, read, scale, values
from resampling import REPS, SEED, draw_blocks, year_samples, station_stat
from spec import BANDS, PROB, Case, YEARS
from verification import ENDPOINTS, LEADS, Panel, VERIFY, save_table


def score_path(p, law, pred, name):
    # A path must have 90 observed days and qualify for complete-window scoring.
    ok = p.keep(mode="complete")[..., ENDPOINTS.index("D1-90")]
    if not ok.any():
        return []
    truth = p.yday
    sd = windows(p.scale)
    rows = []
    for lv in LEVELS:
        for kind in ["path", "empirical", "gaussian"]:
            yes = np.ones_like(ok)
            width = np.zeros_like(ok, dtype=float)
            count = np.zeros_like(ok, dtype=float)
            for j, key in enumerate(LEADS):
                low, high = intervals(law, key, pred[..., j], sd[..., j], lv, kind)
                covered = (truth[..., j] >= low) & (truth[..., j] <= high)
                yes &= covered
                width += high - low
                count += covered
            rows.append(
                dict(
                    **p.keys,
                    model=name,
                    law=kind,
                    level=lv,
                    n=int(ok.sum()),
                    sites=int(ok.any(0).sum()),
                    all_days=weighted(yes, ok),
                    fraction_days=weighted(count / 90, ok),
                    width=weighted(width / 90, ok),
                )
            )
    return rows


def record(p, model, law, key, mask, stats):
    n = mask.sum(0)
    ok = n > 0
    ii = np.nonzero(mask)[1]
    row = {}
    for k, v in stats.items():
        assert np.isfinite(v).all()
        row[k] = (np.bincount(ii, weights=v, minlength=p.m)[ok] / n[ok]).mean()
    return dict(
        **p.keys,
        model=model,
        law=law,
        endpoint=key,
        sites=int(ok.sum()),
        n=int(mask.sum()),
        **row,
    )


def assess(p, name, law, daily=False):
    keep = p.keep(mode="complete")
    pred = p.pred(name)
    c = p.band(pred)
    sc = windows(p.scale)
    rows = []
    days = []
    extra = np.zeros_like(c)
    for j, (key, (a, b)) in enumerate(BANDS.items()):
        select = keep[..., j]
        if not select.any():
            continue
        mu = c[..., j][select]
        s = scale(p.scale, a, b)[select]
        y = p.yband[..., j][select]
        for mode in (
            ["empirical", "gaussian", "independent"]
            if a != b
            else ["empirical", "gaussian"]
        ):
            ind = (
                independent_sd(law, p.scale, a, b)[select]
                if mode == "independent"
                else None
            )
            stats = values(law, key, mu, s, y, mode, ind)
            rows.append(record(p, name, mode, key, select, stats))
            if mode == "empirical":
                extra[..., j][select] = stats["crps"]
    path = score_path(p, law, pred, name)
    if daily:
        use = p.keep(daily=True)
        for j, key in enumerate(LEADS):
            select = use[..., j]
            if not select.any():
                continue
            mu = pred[..., j][select].astype(float)
            s = sc[..., j][select].astype(float)
            y = p.yday[..., j][select]
            stats = values(law, key, mu, s, y, "empirical")
            days.append(record(p, name, "empirical", key, select, stats))
    return rows, days, path, extra


def main():
    from freeze import require_seal

    require_seal()
    laws = {k: read(k) for k in PROB}
    rows = []
    daily = []
    paths = []
    sample = []
    point = []
    start = time.monotonic()
    for region in ("original", "additional"):
        for yr in YEARS:
            p = Panel(Case(region, yr))
            keep = p.keep(mode="complete")
            losses = {}
            for model, law in laws.items():
                a, b, c, v = assess(p, model, law, region == "original")
                rows.extend(a)
                daily.extend(b)
                paths.extend(c)
                losses[model] = v
            if region == "original":
                e = losses["season"] - losses["split"]
                weights = draw_blocks(
                    p.n, 90, REPS, np.random.default_rng(SEED + yr * 1000 + 90)
                )
                beta = station_stat(e, keep, weights, root=False)
                sample.append(beta)
                point.append(station_stat(e, keep, np.ones((1, p.n)), root=False)[0])
            print(region, yr, round(time.monotonic() - start, 2), flush=True)
    point = np.stack(point)
    parts = year_samples(point, np.stack(sample), seed=SEED + 90)
    draws = parts["combined"]
    # If a resampled block contains no complete records, preserve the denominator.
    n = np.isfinite(draws).sum(0)
    a, b = np.nanquantile(draws, [0.025, 0.975], axis=0)
    save_table(
        pd.DataFrame(
            dict(
                endpoint=ENDPOINTS,
                gain=point.mean(0),
                lower=a,
                upper=b,
                valid_replicates=n,
            )
        ),
        "crps_gain",
    )
    for records, key in [
        (rows, "uncertainty"),
        (daily, "uncertainty_daily"),
        (paths, "simultaneous_paths"),
    ]:
        tab = pd.DataFrame(records)
        save_table(tab, key + "_years", VERIFY)
        cols = ["region", "model", "law", "level" if records is paths else "endpoint"]
        use = [
            k
            for k in tab.columns
            if k not in [*cols, "year", "layout", "period", "sample", "n", "sites"]
        ]
        summary = tab.groupby(cols)[use].mean()
        summary["years"] = tab.groupby(cols).year.nunique()
        summary["n"] = tab.groupby(cols).n.sum()
        summary["site_years"] = tab.groupby(cols).sites.sum()
        save_table(summary.reset_index(), key)


if __name__ == "__main__":
    main()
