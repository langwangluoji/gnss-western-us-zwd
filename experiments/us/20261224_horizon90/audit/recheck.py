"""Independent check of saved summaries, support and 2026 sensitivities after scoring."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from daily import OUT, dump, sha
from freeze import require_seal
from spec import BANDS, PRIMARY, Case
from verification import TABLES, VERIFY, observed, save_table

KEEP = ("season", "split", "persistence", "gru", "ridge", "linear", "fast_only",
        "slow_only", "harmonic", "prior_year", "twelve", "terrain", "terrain_fast",
        "ngl_split", "free", "attention", "tree")


def table(name, folder=TABLES):
    return pd.read_csv(folder / (name + ".csv"))


def audit_rows(case, main):
    """Rebuild the cohort using direct day slices, no prefix sums or scoring routines."""
    n = 365 + int(case.year % 4 == 0)
    m = 90
    y = observed(case)[:n].astype("f8")
    nobs = np.isfinite(y).sum(0)
    minimum, minorigins = (60, 10) if case.soundings else (180, 30)
    data = main[(main.region == case.name) & (main.year == case.year)]
    count = 0
    discrepancy = 0.
    for name in ["season", "split", "persistence", "gru"]:
        traj = case.read(name)[:n-m]
        for ep in ["D1", *PRIMARY]:
            start, stop = BANDS[ep]
            actual = np.stack([y[i:i+n-m] for i in range(start, stop+1)], axis=2)
            diffs = traj[:, :, start-1:stop].astype(float) - actual
            mask = np.isfinite(actual)
            nper = np.count_nonzero(mask, axis=2)
            valid = 5 * nper >= 4 * (stop + 1 - start)
            use = (nobs >= minimum) & (valid.sum(0) >= minorigins)
            errors = np.nansum(diffs, 2) / np.maximum(nper, 1)
            errors[~valid] = np.nan
            errors = errors[:, use]
            row, = data[(data.model == name) & (data.endpoint == ep)].itertuples()
            assert use.sum() == row.sites
            assert np.isfinite(errors).sum() == row.records
            assert np.isfinite(diffs[mask]).all()
            observed_scores = np.array([
                np.sqrt(np.nanmean(errors**2, 0)).mean(),
                np.nanmean(abs(errors), 0).mean(),
                np.nanmean(errors, 0).mean(),
                np.sqrt(np.nanmean(errors**2))])
            expected = np.array([row.rmse, row.mae, row.bias, row.pooled_rmse])
            np.testing.assert_allclose(observed_scores, expected, atol=1.e-8, rtol=0)
            discrepancy = max(discrepancy, float(np.max(np.abs(observed_scores-expected))))
            count += 1
    return count, discrepancy


def matched_years(windows):
    """Keep partial assessment separate; same cutoff in each earlier calendar year."""
    m = windows[(windows.region.isin(["original", "additional"]))
                & (windows["sample"] == "pair") & (windows["mode"] == "standard")
                & ((windows.period == "nov") | ((windows.year == 2026) & (windows.period == "main")))]
    common = m[m.model.isin(KEEP)].groupby(["region", "model"]).year.transform("nunique")
    m = m.loc[common[common == 5].index].copy()
    assert len(m) == len(m.drop_duplicates(["region", "year", "model", "endpoint"]))
    base = m[m.model == "season"][["region", "year", "endpoint", "rmse"]]
    m = m.merge(base.rename(columns={"rmse":"seasonal_rmse"}), on=["region", "year", "endpoint"],
                validate="many_to_one")
    m["gain"] = m.seasonal_rmse - m.rmse
    save_table(m.drop(columns=["layout","sample","mode","period"]), "through_november")
    annual = m.groupby(["region","model","endpoint"])
    k = annual[["seasonal_rmse","rmse","mae","bias","gain"]].mean()
    k["positive"] = annual.gain.agg(lambda x: (x>0).sum())
    k["years"] = annual.year.nunique()
    save_table(k.reset_index(), "matched_five_years")


def variations(w):
    subset = w[w.model.isin(KEEP) & (w.year != 2026)]
    cols = ["region","sample","period","mode","model","endpoint"]
    values = ["rmse","mae","bias","sites","records"]
    a = subset.groupby(cols + ["year"])[values].mean().reset_index()
    stats = a.groupby(cols)[values[:3]].mean()
    stats["years"] = a.groupby(cols).year.nunique()
    stats["site_years"] = a.groupby(cols).sites.sum()
    stats["records"] = a.groupby(cols).records.sum()
    stats = stats.reset_index()
    stats = stats[stats.endpoint.isin(["D1","D1-7",*PRIMARY])]
    save_table(stats[~((stats["sample"] == "pair") & (stats["mode"] == "standard")
                      & (stats.period == "main"))], "support_checks")
    # Explicitly publish the annual and site denominators of the four-year main study.
    keep = a[(a["sample"] == "pair") & (a["mode"] == "standard") &
             (a.period == "main") & a.model.isin(["season","split","gru","persistence"])]
    save_table(keep, "paired_years")


def checks():
    revision = require_seal()
    t = table("windows_all", VERIFY)
    main = t[(t["sample"] == "pair") & (t["mode"] == "standard")
             & (t.period == "main") & (t.year != 2026)]
    s = table("windows_summary")
    group = ["region","model","endpoint"]
    avg = main.groupby(group+["year"]).rmse.mean().groupby(level=group).mean()
    np.testing.assert_allclose(avg, s.set_index(group).sort_index().rmse, atol=1.1e-8, rtol=0)
    # All published differences have the declared sign and use the same point metric.
    vals = s.set_index(group).rmse
    e = table("block_windows")
    differences = [vals[r.region,r.baseline,r.endpoint] - vals[r.region,r.model,r.endpoint]
                   for r in e.itertuples()]
    np.testing.assert_allclose(e.gain, differences, atol=1.6e-8, rtol=0)
    a = table("decomposition")
    np.testing.assert_allclose(a.d1_7+a.d8_30+a.d31_90, a.reduction, atol=2.1e-8, rtol=0)
    np.testing.assert_allclose(a.cross-a.cost, a.reduction, atol=1.6e-8, rtol=0)
    for k in ("50","80","90","95"):
        u = table("uncertainty")
        assert u["cover"+k].between(0,1).all() and (u["width"+k] >= 0).all()
    for k in ("2022","2023","2024","2025"):
        assert ((e["y"+k] > 0).sum() > 0)
    cnt, mx = 0, 0.
    for panel in ["original","additional","balloon"]:
        for yr in range(2022,2026):
            n, ep = audit_rows(Case(panel,yr), main)
            cnt += n
            mx = max(mx,ep)
            print(panel,yr,cnt,mx,flush=True)
    matched_years(t)
    variations(t)
    paths = sorted(TABLES.glob("*.csv"))+sorted(TABLES.glob("*.json"))
    details = {p.name:sha(p) for p in paths}
    for p in paths:
        if p.suffix == ".csv":
            d = pd.read_csv(p)
            assert not d.empty and not d.duplicated().any()
            assert not np.isinf(d.select_dtypes("number")).any().any()
    result = dict(source_commit=revision, independent_slices=cnt, metrics_per_slice=4,
                 maximum_discrepancy_mm=mx, checked_windows=len(avg),
                 checked_differences=len(e), decomposition_rows=len(a), evidence=details)
    dump(result,HERE / "receipt.json")
    print("Independent checks passed",len(details),flush=True)


if __name__ == "__main__":
    checks()
