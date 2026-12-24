"""Directional, calendar and missing-data checks. No 2026 target measurements."""

import numpy as np
import pandas as pd
import pytest

from stable_design import REGIONS, STORE, F, ORIG
from stable_issue import BASES, METHODS, early_only, material, validate, files
from verify_stable import (
    Panel,
    BANDS,
    INDEX,
    resample,
    daily,
    check,
    average,
    differences,
    TAGS,
    decide,
    spatial,
    WEEKS,
)
from verify_changes import (
    align,
    aggregate,
    metrics,
    historic,
    integrity,
    METHODS as DIFFERENCES,
)
from resampling import station_stat


def fake(n=334, m=5):
    rng = np.random.default_rng(n)
    y = rng.uniform(5, 50, (n, m))
    y[:157, -1] = np.nan
    y[30:56, 1] = np.nan
    pred = {k: daily(rng.uniform(10, 50, (n, m))).astype("f4") for k in METHODS}
    e = pred["split"][..., :7]
    for k in BASES:
        pred["short_" + k] = early_only(pred[k], e)
    xy = np.stack([np.floor(np.arange(m) / 2), -120 + np.zeros(m)], -1)
    return Panel("west", y, pred, xy)


def test_leads():
    f = fake()
    assert np.array_equal(f.obs[0], f.y[1:91].T, equal_nan=True)
    assert np.array_equal(f.obs[-1], f.y[-90:].T, equal_nan=True)
    assert len(f.obs) == len(ORIG)
    assert not f.mask()[:, -1].any()
    assert WEEKS["W13"] == (85, 90)
    # Identical days but disjoint availability effects.
    assert not f.mask("weeks", "complete")[29, 1, 0]
    assert f.mask("band", "standard")[0, 1, list(BANDS).index("D1-30")]
    assert not f.mask("band", "complete")[0, 1, list(BANDS).index("D1-30")]
    for key, (a, b) in BANDS.items():
        j = list(BANDS).index(key)
        valid = f.valid[..., a - 1 : b]
        e = np.sum(
            f.issued["short_B"][..., a - 1 : b], axis=-1, dtype=float, where=valid
        )
        x = f.mean(f.issued["short_B"], "band")
        np.testing.assert_allclose(
            e / np.maximum(1, valid.sum(-1)), x[..., j], atol=1e-10
        )


def test_root_and_contrasts():
    f = fake()
    d = f.scores()
    allrows = pd.concat([d.assign(region=k) for k in REGIONS], ignore_index=True)
    means = average(allrows)
    s, reps, n = resample(f, 31)
    assert len(reps) == 4 and n == 2
    rows = []
    for fam, items in TAGS.items():
        for j, (e, c, m) in enumerate(items):
            for reg in (*REGIONS, "mean"):
                rows.append(
                    dict(
                        family=fam,
                        scheme="90",
                        region=reg,
                        endpoint=e,
                        base=c,
                        model=m,
                        gain=s[fam][j],
                        positive=3,
                        lower=0.1 if fam == "early" else -1,
                    )
                )
    table = pd.DataFrame(rows)
    check(pd.concat([allrows, means.assign(region="mean")], ignore_index=True), table)
    assert decide(table).joint.sum() == 2
    table.loc[table.base == "persistence", "positive"] = 1
    assert not decide(table).joint.any()
    assert np.array_equal(
        reps["90"]["stability"], resample(f, 31)[1]["90"]["stability"]
    )


def test_spatial_one_cell():
    q = fake()
    e, m = q.loss()
    d, n = spatial(e, m, np.zeros_like(q.xy), 11, 1)
    u = station_stat(e, m, np.ones((1, len(q.obs))))
    assert n == 1
    np.testing.assert_allclose(d, np.repeat(u, len(d), axis=0), atol=1e-10)


def test_matched_dates():
    a = fake(366, 3)
    b = fake(334, 3)
    u = dict(obs=a.obs, n=a.nobs, p=a.issued)
    v = dict(obs=b.obs, n=b.nobs, p=b.issued)
    u["p"]["R"] = np.ones_like(a.obs)
    v["p"]["R"] = np.ones_like(b.obs)
    u["p"]["short_R"] = early_only(a.issued["R"], a.issued["split"][..., :7])
    v["p"]["short_R"] = early_only(b.issued["R"], b.issued["split"][..., :7])
    for lag in (0, 90):
        ok, y, p = align(u, v, 2024, lag)
        assert len(ok) == 244 - 59 - lag
        ref = (b.obs[59:, 0] - a.obs[60:245, 0]) / np.sqrt(2)
        if lag:
            ref = (ref[90:] - ref[:-90]) / np.sqrt(2)
        np.testing.assert_allclose(y[:, 0], ref, atol=1e-12)
        assert not ok[:, 2].any()
        z = pd.DataFrame(aggregate(ok, y, p, "D31-90"))
        assert set(z.model) == set(DIFFERENCES)
        f = metrics(z.assign(s_sq=1.0, s_rmse=1.0))
        assert not np.any(f[f.model == "R"].vs_zero)
        assert np.allclose(f[f.model == "R"].rmse, f[f.model == "short_R"].rmse)


@pytest.mark.skipif(
    not (STORE / "histories").exists(), reason="needs reference-only replays"
)
def test_historical_checks():
    rows = integrity().set_index(["study", "region", "year"])
    for y in [2019, 2024]:
        h = historic("japan", y, rows.loc[("transfer", "japan", y)])
        assert h["p"]["T"].shape == h["obs"].shape


@pytest.mark.skipif(
    not (F / "files.csv").exists() or not files("west")[-1].exists(),
    reason="needs local issues",
)
def test_issued_paths():
    for reg in REGIONS:
        p, m = material(reg)
        validate(p)
        assert len(m["origins"]) == 244
        assert m["clipping"].shape == (6,)
        for k in BASES:
            assert not np.shares_memory(p[k], p["short_" + k])
        assert np.array_equal(p["paired"][..., :7], p["ordinary"][..., :7])
