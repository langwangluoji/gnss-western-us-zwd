"""Exploratory influence of extreme processing discrepancies and short sites.

Report the original common set throughout, deletion of the largest absolute
interval-minus-IGRA discrepancy, adequately sampled stations and the pooled
alternative. Use no learned response to select an observation or station.
"""

import argparse
import numpy as np
import pandas as pd
from domain import HERE, digest, table, dump
from vertical_score import predicted, METHODS, ByStation
from profile_reading import series, mask, methods, pooled
from resampling import stats


def subsets(data):
    primary = mask(data, 500, True)
    d = data.loc[primary]
    dev = abs(d.interval500 - d.igra500)
    largest = int(dev.idxmax())
    n = d.groupby("station").size()
    assert np.isfinite(dev).all()
    return {
        "all": primary,
        "omit_one": primary & (data.index.to_numpy() != largest),
        "reported_height": primary & (data.fallback == 0).to_numpy(),
        "min100": primary & data.station.isin(n[n >= 100].index).to_numpy(),
    }


def fingerprint(data):
    r = []
    for key, use in subsets(data).items():
        q = data[use]
        d = np.abs(q.interval500 - q.igra500)
        r.append(
            dict(
                set=key,
                profiles=len(q),
                sites=q.station.nunique(),
                smallest=q.groupby("station").size().min(),
                rmse=(d**2).mean() ** 0.5,
                mean=d.mean(),
                median=d.median(),
                p95=d.quantile(0.95),
                maximum=d.max(),
                max_share=(d.max() ** 2) / (d**2).sum(),
                count_over1=(d > 1).sum(),
            )
        )
    return pd.DataFrame(r)


def run(smoke=False):
    obs = series()
    tags = ("continued", "kriging") if smoke else METHODS
    members, frame = predicted(obs, "2019", tags)
    status = fingerprint(frame)
    print(status.round(4).to_string(index=False))
    out = []
    for key, use in subsets(frame).items():
        data = frame[use]
        b = ByStation(data.hour.to_numpy(), data.station.to_numpy(), 2019)
        for target, ref in methods(data, 500).items():
            stat = {"macro": {}, "pool": {}}
            for name, stack in members.items():
                v = stack[:, use]
                est = [(name, v[:, :, 0] - v[:, :, 2])]
                if name == "continued":
                    est.append(
                        ("continued_post", v[:, :, 0] * (1 - np.exp(-500 / 2200)))
                    )
                for label, y in est:
                    err = y - ref
                    stat["macro"][label] = b.score(err)[0]
                    rmse = np.mean([pooled(b, x)["rmse"] for x in err], axis=0)
                    np.testing.assert_allclose(
                        rmse[0], np.sqrt((err**2).mean(1)).mean(), atol=1.0e-9
                    )
                    stat["pool"][label] = rmse
            for how, vals in stat.items():
                for i, j in (
                    ("111", "110"),
                    ("111", "full_raw"),
                    ("continued", "continued_post"),
                    ("column_adaptive", "column_fixed"),
                    ("column_adaptive", "111"),
                ):
                    if i in vals and j in vals:
                        vals[i + "-" + j] = vals[i] - vals[j]
                out.append(
                    stats(vals).assign(
                        set=key,
                        score=how,
                        source=target,
                        records=len(data),
                        stations=data.station.nunique(),
                    )
                )
    summary = pd.concat(out, ignore_index=True)
    if not smoke:
        expected = pd.read_csv(HERE / "profile_estimators.csv")
        left = summary[(summary.set == "all") & (summary.score == "macro")]
        test = left.merge(
            expected, on=["source", "name"], suffixes=("", "_external"), validate="1:1"
        )
        assert len(test) == len(left)
        for m in ("estimate", "lo", "hi"):
            np.testing.assert_allclose(
                test[m], test[m + "_external"], atol=5e-10, rtol=1e-9
            )
        table(HERE / "profile_influence.csv", summary)
        table(HERE / "profile_deviations.csv", status)
        dump(
            HERE / "profile_influence.json",
            dict(
                exploratory=True,
                protocol="After seeing 2019 processing discrepancies and the sparse count in one station. No target records or model changes.",
                anchors={
                    k: digest(HERE / k)
                    for k in [
                        "profile_estimators.csv",
                        "profile_rows.json",
                        "vertical_predictions.json",
                        "profile_influence.py",
                        "profile_influence.csv",
                        "profile_deviations.csv",
                    ]
                },
            ),
        )
    print(
        summary[
            (summary.source == "interval")
            & (summary.name == "continued-continued_post")
        ][["set", "score", "estimate", "lo", "hi"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
