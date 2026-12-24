"""Conservation of label contrasts under incomplete daily verification."""

import numpy as np
import pandas as pd
import pytest
from match_sites import selected, verify_plan, PERIOD
from paired_daily import matched
from matched_scores import score, summarize, validate_summary


def test_no_receiver_used_as_input():
    d = selected()
    assert len(d) == 22 and d.receiver.is_unique
    for reg in PERIOD:
        _, r = verify_plan(reg)
        assert set(r.station).isdisjoint(d[d.region == reg].receiver)


def test_sampling_and_missing_bins():
    date = pd.to_datetime(["2024-01-01", "2024-02-29", "2024-12-31"])
    f = pd.DataFrame(
        dict(
            z=[12, 16, 15],
            n=[2] * 3,
            date=date,
            lo=date + pd.Timedelta(hours=11, minutes=10),
            hi=date + pd.Timedelta(hours=23, minutes=31),
        )
    )
    day = np.arange(366.0)
    h = day[:, None] + np.arange(24)
    h[59, 23] = np.nan
    d = matched(f, day, h, 2024)
    np.testing.assert_equal(d.H.values, np.array([17, np.nan, 382]))
    assert d.common.tolist() == [True, False, True]
    f.at[2, "hi"] += pd.Timedelta(hours=1)
    with pytest.raises(AssertionError):
        matched(f, day, h, 2024)


def test_equal_day_support_and_additive_errors():
    rng = np.random.default_rng(2112)
    y = rng.uniform(30, 150, (365, 3))
    y[rng.uniform(size=365) < 0.1] = np.nan
    p = {"season": rng.normal(65, 4, (275, 90)), "split": rng.normal(80, 8, (275, 90))}
    d = pd.DataFrame(score(y, p)).query("model=='split' and endpoint=='D1-30'").iloc[0]
    a = []
    for i in range(275):
        data = y[i + 1 : i + 31]
        m = np.isfinite(data).all(1)
        if m.sum() < 24:
            continue
        s, h, g = data[m].mean(0)
        c, f = (p[k][i, :30][m].mean() for k in ("season", "split"))
        a.append(
            [(s - f) ** 2, (c - s) ** 2, 2 * (f - c) * (s - h), 2 * (f - c) * (h - g)]
        )
    assert len(a) == d.starts
    emp = np.mean(a, axis=0)
    np.testing.assert_allclose(
        [d.S_rmse, d.S_rmse_gain, d.SH_product, d.HG_product],
        [np.sqrt(emp[0]), np.sqrt(emp[1]) - np.sqrt(emp[0]), emp[2], emp[3]],
        atol=1e-10,
    )
    assert score(np.full_like(y, np.nan), p) == []
    broken = y.copy()
    broken[0] = [1, 2, np.nan]
    with pytest.raises(AssertionError):
        score(broken, p)


def test_missing_years_preserved():
    rng = np.random.default_rng(3117)
    frames = []
    for st, level, years in [
        ("R1", 2, [2022, 2025]),
        ("R2", 10, [2022, 2023, 2024]),
        ("R3", 10, [2022, 2025]),
    ]:
        for y in years:
            v = rng.normal(50, 4, (365, 3))
            z = {k: rng.normal(50, 4, (275, 90)) for k in ["season", "split"]}
            frames.append(
                pd.DataFrame(score(v, z)).assign(
                    region="west", year=y, radius=level, station=st
                )
            )
    by, summary = summarize(pd.concat(frames, ignore_index=True))
    validate_summary(summary)
    assert summary[summary.limit == 2].years.eq(2).all()
    assert summary[summary.limit == 10].years.eq(4).all()
    assert summary[summary.limit == 2].deletions.eq(0).all()
    assert summary[summary.limit == 10].deletions.eq(2).all()
