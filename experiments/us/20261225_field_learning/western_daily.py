"""Arithmetic reconciliation of three existing western daily panels.

This is a crosswalk for an earlier sealed protocol. Read only existing
station lists, source attributions and aggregate scores, never hourly
observations or predictions. No effect on daily or hourly model selection.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from domain import H, HERE, US, table, digest, dump

E = H / "evidence"
W = US / "20261225_window_skill" / "western"
D = HERE / "daily_evidence"
COHORTS = ("original", "additional", "balloon")
END = ("D30", "D90", "D1-30", "D1-90", "D31-90")
INPUTS = {}


def take(file, root=E):
    p = root / (file + ".csv")
    INPUTS[str(p.relative_to(US).as_posix())] = digest(p)
    return pd.read_csv(p, float_precision="round_trip")


def matched():
    d = take("paired_years")
    q = d[
        (d["sample"] == "pair")
        & (d["mode"] == "standard")
        & (d.period == "main")
        & d.region.isin(COHORTS)
        & d.endpoint.isin(END)
    ]
    assert len(q) == 3 * 4 * 4 * 5
    assert set(q.model) == {"season", "split", "persistence", "gru"}
    assert set(q.year) == {2022, 2023, 2024, 2025}
    key = ["region", "endpoint", "year"]
    obs = q.groupby(key)[["sites", "records"]]
    assert obs.nunique().eq(1).all().all()
    data = (
        q.pivot(index=key, columns="model", values="rmse")
        .join(obs.first())
        .reset_index()
    )
    u = take("windows_summary").set_index(
        ["region", "endpoint", "model"], verify_integrity=True
    )
    main = take("block_windows")
    main = main[
        (main["mode"] == "combined")
        & (main.baseline == "season")
        & (main.model == "split")
        & (main.block == 90)
    ].set_index(["region", "endpoint"], verify_integrity=True)
    direct = take("lead_by_duration", H / "audit")
    direct = direct[(direct.model == "gru") & (direct.baseline == "season")].set_index(
        ["start", "stop"]
    )
    rows = []
    for (group, endpoint), values in data.groupby(key[:2]):
        age = [int(a) for a in endpoint[1:].split("-")]
        for tag in ("split", "gru", "persistence"):
            actual = values[tag].to_numpy()
            base = values.season.to_numpy()
            gain = base - actual
            v = main.loc[(group, endpoint)]
            np.testing.assert_allclose(
                [actual.mean(), base.mean()],
                [u.loc[(group, endpoint, k), "rmse"] for k in [tag, "season"]],
                rtol=0,
                atol=1.1e-8,
            )
            ci = {}
            if tag == "split" or (tag == "gru" and group == "original"):
                if tag == "gru":
                    v = direct.loc[age[0], age[-1]]
                np.testing.assert_allclose(
                    gain,
                    v[["y" + str(y) for y in values.year]].to_numpy(float),
                    rtol=0,
                    atol=2e-8,
                )
                np.testing.assert_allclose(gain.mean(), v.gain, rtol=0, atol=2e-8)
                ci = dict(
                    lo=v.simultaneous_low,
                    hi=v.simultaneous_high,
                    family="five windows"
                    if tag == "split"
                    else "all durations and starts",
                )
            loo = (gain.sum() - gain) / (len(gain) - 1)
            rows.append(
                dict(
                    region=group,
                    endpoint=endpoint,
                    model=tag,
                    station_years=values.sites.sum(),
                    issues=values.records.sum(),
                    season=base.mean(),
                    rmse=actual.mean(),
                    gain=gain.mean(),
                    wins=(gain > 0).sum(),
                    omit_min=loo.min(),
                    omit_max=loo.max(),
                    **{"y" + str(year): val for year, val in zip(values.year, gain)},
                    **ci,
                )
            )
    return data, pd.DataFrame(rows)


def matched_calendar():
    x = take("through_november")
    q = x[
        (x.region == "original") & x.model.isin(["split", "gru"]) & x.endpoint.isin(END)
    ]
    assert len(q) == 5 * 2 * 5
    np.testing.assert_allclose(q.seasonal_rmse - q.rmse, q.gain, atol=2e-8, rtol=0)
    f = take("matched_five_years").set_index(["region", "model", "endpoint"])
    pivot = q.pivot(
        index=["region", "model", "endpoint"], columns="year", values="gain"
    )
    np.testing.assert_allclose(
        pivot.mean(1), f.loc[pivot.index, "gain"], rtol=0, atol=2e-8
    )
    np.testing.assert_array_equal((pivot > 0).sum(1), f.loc[pivot.index, "positive"])
    pivot["mean"] = pivot.mean(1)
    return pivot.reset_index()


def explain(summary):
    v = take("summary", W)
    v = v[
        (v.cutoff == 7)
        & (v.baseline == "season")
        & (v.support == "standard")
        & v.panel.isin(COHORTS)
        & v.model.isin(["split", "gru"])
    ]
    assert len(v) == 12
    np.testing.assert_allclose(
        v.total, v.early_self + v.early_cross + v.later_added, atol=2.1e-8, rtol=0
    )
    np.testing.assert_allclose(
        v.total, v.baseline_rmse - v.model_rmse, atol=2e-8, rtol=0
    )
    s = summary.set_index(["region", "model", "endpoint"])
    for a in v.itertuples():
        r = s.loc[(a.panel, a.model, "D1-" + str(a.length))]
        assert r.issues == a.valid_starts and r.station_years == a.site_years
        np.testing.assert_allclose(r.gain, a.total, atol=2e-8, rtol=0)
    return v[
        [
            "panel",
            "model",
            "length",
            "site_years",
            "valid_starts",
            "early_self",
            "early_cross",
            "later_added",
            "total",
        ]
    ]


def locations():
    sites = take("station_geometry", H)
    a = sites[sites.role == "test"]
    assert len(a) == 222 and a.station.is_unique
    assert a.lat.between(25, 50).all() and a.lon.between(-125, -110).all()
    g = take("stations", HERE / "western_sources")
    assert len(g) == 432 and g.station.is_unique and not set(a.station) & set(g.station)
    meta = take("station_citations", H)
    out = meta[meta.station.isin(a.station)].copy()
    assert len(out) == len(a) and out.station.is_unique
    return out.sort_values("station")


def main():
    annual, summary = matched()
    calendar = matched_calendar()
    terms = explain(summary)
    original = locations()
    out = {
        "annual": annual,
        "windows": summary,
        "five_partial": calendar,
        "gain_identity": terms,
        "daily_credits": original,
    }
    for name, data in out.items():
        table(D / (name + ".csv"), data)
    dump(
        D / "checks.json",
        dict(
            scope="Western only. The previous forecast experiment, 2022–25. Five_partial uses January to November of 2022–26. Positive gain means improvement. Direct GRU intervals use a separate exploratory family. No new tests on these sites.",
            years=[2022, 2023, 2024, 2025],
            panels=list(COHORTS),
            endpoints=list(END),
            daily_protocol=digest(H / "seal.json"),
            sources=INPUTS,
            code=digest(Path(__file__)),
            checked={
                k: dict(rows=len(v), file=digest(D / (k + ".csv")))
                for k, v in out.items()
            },
        ),
    )
    print("verified", [(k, len(v)) for k, v in out.items()])


if __name__ == "__main__":
    main()
