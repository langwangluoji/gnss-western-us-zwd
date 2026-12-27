"""Retrospective paired checks at archived IGRA launch times. No network fitting."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
F = OUT.parents[1] / "20261225_field_learning"
sys.path.insert(0, str(F))
from domain import H, STORE, read, table  # noqa: E402
from vertical_score import observations, predicted, ByStation, METHODS, LEVELS  # noqa: E402
from resampling import stats, DRAWS  # noqa: E402

ADAPT = "column_adaptive"
FIXED = "column_fixed"
POST = ADAPT + "_post"
COMPARISONS = [(ADAPT, FIXED), (ADAPT, "111"), (ADAPT, POST), ("111", "110")]
METHODS_USED = (ADAPT, FIXED, POST, "111", "110")
SEASONS = ["DJF", "MAM", "JJA", "SON"]
HEIGHTS = ["below1000", "atleast1000"]
COMP = ["layer", "upper", "total"]


def load():
    files = [r for r in read(F / "vertical_predictions.json") if r["layout"] == "ngl"]
    assert len(files) == 13
    for row in files:
        stem = f"ngl_{row['model']}_{row['seed']}"
        assert read(STORE / f"vertical/issued/{stem}.json") == row
    forecasts, data = predicted(observations("2022-25", "release"), "2022-25", METHODS)
    mask = data.igra500.notna() & (data.gap500 <= 500)
    df = data[mask].copy().reset_index(drop=True)
    assert len(df) == 33974 and df.station.nunique() == 18
    assert df.integral.notna().all() and not df.duplicated(["station", "hour"]).any()
    geo = pd.read_csv(H / "sonde_sites.csv").set_index("station")
    df["H"] = geo.loc[df.station, "H"].values
    assert df.H.notna().all()
    df["height_group"] = np.where(df.H < 1000, HEIGHTS[0], HEIGHTS[1])
    df["season"] = np.array(SEASONS)[df.release.dt.month.to_numpy() % 12 // 3]
    counts = pd.crosstab(df.station, df.season)[SEASONS]
    mask_site = (counts.min(1) >= 60) & (counts.sum(1) >= 365)
    df["balanced"] = mask_site.loc[df.station].to_numpy()
    errors = {}
    for tag in METHODS_USED:
        values = forecasts[ADAPT if tag == POST else tag][:, mask]
        g = values[:, :, 0]
        top = (
            values[:, :, LEVELS.index(500)] if tag != POST else g * np.exp(-500 / 2200)
        )
        layer = g - top - df.igra500.to_numpy()
        upper = top - (df.integral - df.igra500).to_numpy()
        total = g - df.integral.to_numpy()
        np.testing.assert_allclose(layer + upper, total, atol=1e-10)
        errors[tag] = dict(layer=layer, upper=upper, total=total)
    np.testing.assert_array_equal(errors[POST]["total"], errors[ADAPT]["total"])
    return df, errors


def decomposition(engine, x):
    def mean(value):
        # Equal weights within site over launches and seeds.
        return engine.sum(value.mean(0)).sum(0) / engine.count.sum(0)

    components = {k: mean(x[k] ** 2) for k in COMP}
    components["cross2"] = 2 * mean(x["layer"] * x["upper"])
    np.testing.assert_allclose(
        components["total"],
        components["layer"] + components["upper"] + components["cross2"],
        atol=1e-9,
    )
    return components


def summarize(group, df, errors, select):
    sub = df[select]
    engine = ByStation(sub.hour.to_numpy(), sub.station.to_numpy(), 2022, DRAWS)
    sites = sub.groupby("station", sort=True)
    np.testing.assert_array_equal(sites.size().index, engine.names)
    n = len(engine.names)
    assert n >= 2
    meta = dict(group=group, sites=n, launches=len(sub))
    records = []
    draws = {}
    measures = {}
    for tag in METHODS_USED:
        x = {k: e[:, select] for k, e in errors[tag].items()}
        parts = decomposition(engine, x)
        seeds = {}
        for comp in COMP:
            score, site = engine.score(x[comp])
            draws[tag, comp] = score
            seed = np.stack(
                [
                    np.sqrt(engine.sum(e**2).sum(0) / engine.count.sum(0))
                    for e in x[comp]
                ]
            )
            seeds[comp] = seed
            np.testing.assert_allclose(seed.mean(0), site, atol=1e-10)
        measures[tag] = (parts, seeds)
        for j, loc in enumerate(engine.names):
            record = dict(
                group=group,
                method=tag,
                station=loc,
                launches=int(engine.count[:, j].sum()),
            )
            record["height_group"] = sites.height_group.first().loc[loc]
            for c in COMP:
                record[c + "_rmse"] = seeds[c][:, j].mean()
                record[c + "_s17"] = seeds[c][0, j]
                record[c + "_s42"] = seeds[c][1, j]
                record[c + "_mse"] = parts[c][j]
            record["cross2"] = parts["cross2"][j]
            records.append(record)
    family, changes, rows, trade = [], {}, [], []
    for left, right in COMPARISONS:
        a, u = measures[left]
        b, w = measures[right]
        pair = dict(**meta, left=left, right=right)
        k = {c: (a[c] - b[c]).mean() for c in (*COMP, "cross2")}
        np.testing.assert_allclose(
            k["total"], k["layer"] + k["upper"] + k["cross2"], atol=1e-8
        )
        win = {c: u[c].mean(0) < w[c].mean(0) for c in COMP}
        trade.append(
            dict(
                **pair,
                **k,
                both_better=int((win["layer"] & win["total"]).sum()),
                both_worse=int(
                    (
                        (u["layer"].mean(0) > w["layer"].mean(0))
                        & (u["total"].mean(0) > w["total"].mean(0))
                    ).sum()
                ),
            )
        )
        for c in COMP:
            name = f"{left}-{right}:{c}"
            if (
                group == "balanced"
                and left == ADAPT
                and right in (FIXED, "111")
                and c in ("layer", "total")
            ):
                family.append(name)
            changes[name] = draws[left, c] - draws[right, c]
            d = u[c] - w[c]
            leave = (d.mean() * n - d.mean(0)) / (n - 1)
            rows.append(
                dict(
                    **pair,
                    name=name,
                    component=c,
                    rmse_left=u[c].mean(),
                    rmse_right=w[c].mean(),
                    wins=int(win[c].sum()),
                    both_seeds=int(np.all(d < 0, axis=0).sum()),
                    omit_min=leave.min(),
                    omit_max=leave.max(),
                    median=np.median(d.mean(0)),
                )
            )
    if group == "balanced":
        assert len(family) == 4
    estimates = stats(changes, simultaneous=family or None)
    return (
        pd.DataFrame(records),
        pd.DataFrame(rows).merge(estimates, on="name", validate="1:1"),
        pd.DataFrame(trade),
    )


def reconcile(station, summary):
    base = pd.read_csv(F / "vertical_results.csv", dtype={"method": str})
    selected = (
        (base.period == "2022-25")
        & (base.timing == "release")
        & (base.quality == "resolved")
        & (base.offset_m == 500)
        & (base.source == "igra")
    )
    past = base[selected].set_index("method")
    a = station[station.group == "released"].groupby("method")
    for new, old in [
        ("layer_rmse", "macro"),
        ("upper_rmse", "upper_macro"),
        ("total_rmse", "ground_macro"),
    ]:
        np.testing.assert_allclose(
            a[new].mean().loc[list(METHODS_USED)],
            past[old].loc[list(METHODS_USED)],
            atol=1e-8,
            rtol=0,
        )
    ci = pd.read_csv(F / "vertical_changes.csv")
    old = ci[
        (ci.period == "2022-25")
        & (ci.timing == "release")
        & (ci.quality == "resolved")
        & (ci.offset_m == 500)
        & (ci.source == "igra")
    ].set_index(["name", "metric"])
    for row in summary.query("group=='released' and component!='total'").itertuples():
        orig = old.loc[(f"{row.left}-{row.right}", row.component)]
        np.testing.assert_allclose(
            [row.estimate, row.lo, row.hi],
            orig[["estimate", "lo", "hi"]].to_numpy(float),
            atol=1e-8,
            rtol=0,
        )


def run():
    df, errors = load()
    groups = {
        "released": np.ones(len(df), dtype=bool),
        "balanced": df.balanced.to_numpy(),
    }
    for season in SEASONS:
        groups[season] = (df.balanced & (df.season == season)).to_numpy()
    for height in HEIGHTS:
        groups[height] = (df.balanced & (df.height_group == height)).to_numpy()
    frames = [summarize(k, df, errors, m) for k, m in groups.items()]
    station, summary, trade = [pd.concat(xs, ignore_index=True) for xs in zip(*frames)]
    reconcile(station, summary)
    for label, out in [
        ("station", station),
        ("contrasts", summary),
        ("decomposition", trade),
    ]:
        table(OUT / (label + ".csv"), out)
    print(
        summary[summary.sim_lo.notna()][
            [
                "name",
                "sites",
                "launches",
                "rmse_left",
                "rmse_right",
                "estimate",
                "sim_lo",
                "sim_hi",
                "wins",
                "both_seeds",
                "omit_min",
                "omit_max",
            ]
        ].to_string(index=False)
    )
    print(trade[trade.group == "balanced"].to_string(index=False))


if __name__ == "__main__":
    run()
