"""Run without local profiles to check thresholds and the public score summaries."""

import numpy as np
import pandas as pd
from sounding_export import H, HERE, aggregate, digest, load, SOURCES, CONTROL, verify


def test_timing():
    days = pd.date_range("2024-01-01", "2024-12-31")
    n = len(days) - 90
    f = pd.DataFrame(
        {"station": "01A1", "date": days, "integral": np.arange(len(days), dtype=float)}
    )
    f = f[~f.date.between(days[3], days[8])]
    m = np.add.outer(np.arange(n), np.arange(1, 91))[:, None, :]
    scores = aggregate(days, ["01A1"], f, {"season": m}, 2024, "L", "western")
    assert np.allclose(scores.integral, scores.season)
    assert scores.query("endpoint=='D90'").iloc[-1]["last"] == days[-1]
    t = scores.query("endpoint=='D1-30'").iloc[0]
    assert t["days"] == 24 and t.issue == days[0] and t["first"] == days[1]
    assert not (scores.query("endpoint=='D1-7'").issue == days[0]).any()


def test_coverage():
    days = pd.date_range("2019-01-01", "2019-12-31")
    m = np.ones((275, 2, 90)) * 10
    f = pd.concat(
        [
            pd.DataFrame({"station": s, "date": days[:count], "integral": 1.0})
            for s, count in [("U1", 60), ("U2", 59)]
        ]
    )
    a = aggregate(days, ["U1", "U2"], f, {"season": m}, 2019, "L", "western")
    assert set(a.station) == {"U1"} and a.annual_pairs.eq(60).all()
    assert not a.endpoint.eq("D90").any()
    assert a.endpoint.eq("D1").sum() == 59


def test_published():
    q = load(HERE / "verification.json")
    assert q["script"] == digest(HERE / "sounding_export.py")
    filenames = {"layers": "upper", "calendar": "monthly"}
    assert all(
        digest(HERE / (filenames.get(k, k) + ".csv")) == v
        for k, v in q["summary"].items()
    )
    count = pd.read_csv(HERE / "counts.csv")
    assert count.station.nunique() == 10 and count.year.nunique() == 6
    assert count.supplied.sum() == 34434 and count.accepted.sum() == 32262
    assert count.paired_launches.sum() == 2 * 14043
    a = pd.read_csv(HERE / "annual.csv")
    check = verify(a)
    assert sum(v["cells"] for v in check.values()) == 1400
    x = a[a.period == "local"]
    assert set(x.source) == set(SOURCES) and set(x.model) == set(CONTROL)
    assert x.loc[x.model == "split", "year"].min() == 2017
    assert set(a[a.period == "western"].source) == {"integral"}
    w = pd.read_csv(H / "evidence/windows_summary.csv").query(
        "region=='balloon' and model=='linear'"
    )
    pairs = (
        a[(a.period == "western") & (a.model == "linear")]
        .groupby("endpoint")
        .rmse.mean()
    )
    np.testing.assert_allclose(pairs.loc[w.endpoint], w.rmse, atol=1e-7, rtol=0)
