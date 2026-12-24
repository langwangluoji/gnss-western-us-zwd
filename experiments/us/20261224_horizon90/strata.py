"""Prespecified terrain, seasonal, distance and reference-removal diagnostics."""

import json

import numpy as np
import pandas as pd
from daily import OUT, HERE, sha
from products import properties
from scipy.spatial.distance import cdist
from season import xy
from spec import RANDOM, Case, YEARS, PRIMARY
from verification import (
    ENDPOINTS,
    Panel,
    VERIFY,
    archive,
    save_table,
    collapse,
    statistics,
)

EVENTS = ("D1", "D2-7", "D8-14", *PRIMARY)
KEYS = (
    "season",
    "split",
    "aligned",
    "innovation",
    "fast_only",
    "ridge",
    "radial",
    "daily",
    "noland",
    "support",
    "linear",
    "persistence",
    "local",
    "static",
    "terrain",
    "terrain_fast",
    "fixed_mix",
    "free",
)


def splits(panel):
    path = OUT / "srtm_strata.csv"
    manifest = json.loads((HERE / "terrain_check.json").read_bytes())
    assert sha(path) == manifest["sha256"]
    terrain = pd.read_csv(path).set_index("station").loc[panel.names]
    q = panel.case.query()
    r = properties("references")
    dist = cdist(xy(q), xy(r))
    assert np.allclose(dist.min(1), panel.f["nominal_km"], atol=1.0e-5)
    dh = np.abs(q.height.values - r.height.values[dist.argmin(1)])
    active = np.median(panel.f["nearest_km"][: panel.n], 0)
    neff = np.median(np.exp(panel.f["density"][: panel.n, :, 0]), 0)

    def group(a, cut):
        a = np.array(a, dtype=float)
        return np.where(~np.isfinite(a), "unknown", np.where(a < cut, "low", "high"))

    return {
        "elevation_m_1000": group(q.height, 1000),
        "coast_km_50": group(q.coast_km, 50),
        "dh_m_500": group(dh, 500),
        "nominal_km_50": group(dist.min(1), 50),
        "effective_n_4": group(neff, 4),
        "slope_5km_0.05": group(terrain.slope.where(terrain.fraction >= 0.5), 0.05),
        "relief_5km_m_100": group(terrain.relief.where(terrain.fraction >= 0.5), 100),
        "active_nearest_km": np.array(["<25", "25-50", "50-100", "100+"])[
            np.digitize(active, [25.0, 50.0, 100.0])
        ],
    }


def stratify(panel):
    groups = splits(panel)
    score = archive(panel, "rmse")
    rows = []
    for key, levels in groups.items():
        for v in np.unique(levels):
            ix = levels == v
            for name in EVENTS:
                j = ENDPOINTS.index(name)
                valid = ix & np.isfinite(score["split"][:, j])
                if not valid.any():
                    continue
                a = {k: score[k][valid, j].mean() for k in KEYS if k in score}
                rows.append(
                    dict(
                        **panel.keys,
                        field=key,
                        stratum=v,
                        endpoint=name,
                        n=int(valid.sum()),
                        gain=a["season"] - a["split"],
                        innovation_gain=a["aligned"] - a["innovation"],
                        **a,
                    )
                )
    return rows


def intervention(panel):
    out = []
    scores = archive(panel, "rmse")
    near = panel.f["nominal_km"] < 25
    group = {"all": np.ones_like(near), "within25": near, "outside25": ~near}
    for label, mask in group.items():
        for endpoint in EVENTS:
            j = ENDPOINTS.index(endpoint)
            use = mask & np.isfinite(scores["split"][:, j])
            if not use.any():
                continue

            def avg(k):
                return scores[k][use, j].mean()

            row = dict(
                **panel.keys,
                group=label,
                endpoint=endpoint,
                n=use.sum(),
                split=avg("split"),
                hole=avg("hole"),
                season=avg("season"),
                hole_season=avg("hole_season"),
                removed=len(panel.manifest["mask"]["hole"]["removed"]),
                cost=avg("hole") - avg("split"),
                season_cost=avg("hole_season") - avg("season"),
            )
            if panel.case.name == "original":
                x = np.asarray([avg(f"random{k}") for k in range(RANDOM)])
                row.update(
                    random=x.mean(),
                    random_min=x.min(),
                    random_max=x.max(),
                    excess=avg("hole") - x.mean(),
                )
            out.append(row)
    return out


def seasons(p):
    assert p.length == "full"
    quarter = np.array(["DJF", "MAM", "JJA", "SON"])[
        (p.dates.month.to_numpy() % 12) // 3
    ]
    rows = []
    ok = p.keep()
    for key in (
        "season",
        "split",
        "fast_only",
        "ridge",
        "aligned",
        "innovation",
        "prior_year",
    ):
        u = p.band(p.pred(key))
        for s in ["DJF", "MAM", "JJA", "SON"]:
            valid = ok & (quarter[:, None, None] == s)
            valid &= valid.sum(0) >= 15
            tab = collapse(statistics(u, p.yband, valid))
            rows.append(
                pd.DataFrame(
                    dict(year=p.year, season=s, model=key, endpoint=ENDPOINTS, **tab)
                )
            )
    return rows


def main():
    from freeze import require_seal

    require_seal()
    records = []
    cuts = []
    quarters = []
    for region in ["original", "additional", "balloon"]:
        for year in YEARS:
            p = Panel(Case(region, year))
            cuts.extend(intervention(p))
            if region != "balloon":
                records.extend(stratify(p))
            if region == "original" and year < 2025:
                quarters.extend(seasons(Panel(p.case, length="full")))
    raw = pd.DataFrame(records)
    save_table(raw, "strata_years", VERIFY)
    idx = ["region", "field", "stratum", "endpoint"]
    cols = [k for k in (*KEYS, "gain", "innovation_gain") if k in raw]
    frame = raw.groupby(idx)[cols].mean()
    frame["years"] = raw.groupby(idx).year.nunique()
    frame["site_years"] = raw.groupby(idx).n.sum()
    save_table(frame.reset_index(), "strata")
    x = pd.DataFrame(cuts)
    save_table(x, "intervention_years", VERIFY)
    ids = ["region", "group", "endpoint"]
    summary = x.groupby(ids)[
        [
            "split",
            "hole",
            "season",
            "hole_season",
            "removed",
            "cost",
            "season_cost",
            "random",
            "random_min",
            "random_max",
            "excess",
        ]
    ].mean()
    summary["years"] = x.groupby(ids).year.nunique()
    summary["site_years"] = x.groupby(ids).n.sum()
    save_table(summary.reset_index(), "intervention")
    g = pd.concat(quarters)
    save_table(g, "season_by_year", VERIFY)
    s = g.pivot_table(
        index=["season", "endpoint"], columns="model", values="rmse", aggfunc="mean"
    )
    s["gain"] = s.season - s.split if "season" in s.columns else np.nan
    s = s.rename(columns={"season": "baseline"})
    save_table(s.reset_index(), "origin_season")


if __name__ == "__main__":
    main()
