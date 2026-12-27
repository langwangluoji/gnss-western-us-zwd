"""Check aggregate profile results against the original layer tables, without private data."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
US = HERE.parents[1]
OLD = US / "20261225_field_learning"
COMP = ["layer", "upper", "total"]


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=1e-8)


def verify():
    a = pd.read_csv(HERE / "station.csv")
    c = pd.read_csv(HERE / "contrasts.csv")
    d = pd.read_csv(HERE / "decomposition.csv")
    assert not a.duplicated(["station", "group", "method"]).any()
    assert not c.duplicated(["group", "left", "right", "component"]).any()
    assert len(c) == 96 and len(d) == 32
    h = pd.read_csv(US / "20261224_horizon90/sonde_sites.csv").set_index("station")
    np.testing.assert_array_equal(
        a.height_group,
        np.where(h.loc[a.station, "H"] < 1000, "below1000", "atleast1000"),
    )
    for k in COMP:
        vals = a[[k + "_s17", k + "_s42"]]
        close(a[k + "_rmse"], vals.mean(1))
        close(a[k + "_mse"], (vals**2).mean(1))
    close(a.total_mse, a.layer_mse + a.upper_mse + a.cross2)
    # Reconcile every published site-level result for these methods.
    old = pd.read_csv(OLD / "vertical_stations.csv", dtype={"method": str})
    rows = old[
        (old.period == "2022-25")
        & (old.timing == "release")
        & (old.quality == "resolved")
        & (old.offset_m == 500)
        & (old.source == "igra")
    ]
    release = a[a.group == "released"].set_index(["method", "station"]).sort_index()
    past = rows.set_index(["method", "station"]).loc[release.index]
    close(past.n, release.launches)
    close(past.layer_rmse, release.layer_rmse)
    close(past.upper_rmse, release.upper_rmse)
    total = pd.read_csv(OLD / "vertical_results.csv", dtype={"method": str})
    orig = total[
        (total.period == "2022-25")
        & (total.timing == "release")
        & (total.quality == "resolved")
        & (total.offset_m == 500)
        & (total.source == "igra")
    ].set_index("method")
    overall = release.groupby("method").total_rmse.mean()
    close(overall, orig.loc[overall.index].ground_macro)
    # A seasonal MSE weighted by counts must recover the annual MSE per station.
    key = ["method", "station"]
    annual = a[a.group == "balanced"].set_index(key).sort_index()
    seasons = a[a.group.isin(["DJF", "MAM", "JJA", "SON"])].copy()
    assert seasons.launches.min() >= 60 and annual.launches.min() >= 365
    assert len(seasons) == 4 * len(annual) == 300
    assert release.loc[~release.index.isin(annual.index), "launches"].max() < 365
    assert annual.equals(
        a[a.group.isin(["below1000", "atleast1000"])]
        .set_index(key)
        .sort_index()
        .assign(group="balanced")
    )
    close(seasons.groupby(key).launches.sum(), annual.launches)
    for name in ["layer_mse", "upper_mse", "total_mse", "cross2"]:
        w = (
            seasons.assign(weighted=seasons[name] * seasons.launches)
            .groupby(key)
            .weighted.sum()
        )
        close(w / annual.launches, annual[name])
    z = a.set_index(["group", "method", "station"]).sort_index()
    for r in c.itertuples():
        lft = z.loc[(r.group, r.left)]
        rhs = z.loc[(r.group, r.right)]
        np.testing.assert_array_equal(lft.index, rhs.index)
        close(lft.launches, rhs.launches)
        assert len(lft) == r.sites and lft.launches.sum() == r.launches
        name = r.component
        v = lft[name + "_rmse"] - rhs[name + "_rmse"]
        seeds = [name + "_s17", name + "_s42"]
        close(v.mean(), r.estimate)
        close(v.median(), r.median)
        assert (v < 0).sum() == r.wins and (lft[seeds] < rhs[seeds]).all(
            axis=1
        ).sum() == r.both_seeds
        leave = (v.sum() - v) / (len(v) - 1)
        close([leave.min(), leave.max()], [r.omit_min, r.omit_max])
    for r in d.itertuples():
        u = z.loc[(r.group, r.left)]
        w = z.loc[(r.group, r.right)]
        v = u.select_dtypes("number") - w.select_dtypes("number")
        close(
            [r.layer, r.upper, r.total, r.cross2],
            v[["layer_mse", "upper_mse", "total_mse", "cross2"]].mean(),
        )
        assert ((v.layer_rmse < 0) & (v.total_rmse < 0)).sum() == r.both_better
        assert ((v.layer_rmse > 0) & (v.total_rmse > 0)).sum() == r.both_worse
    close(d.layer + d.upper + d.cross2, d.total)
    family = c[c.sim_lo.notna()]
    assert len(family) == 4 and family.critical.nunique() == 1
    assert family.valid_draws.eq(4096).all() and family.group.eq("balanced").all()
    close(family.estimate - family.critical * family.se, family.sim_lo)
    close(family.estimate + family.critical * family.se, family.sim_hi)
    print("Matched station, season, height, seed, residual and interval checks passed.")


if __name__ == "__main__":
    verify()
