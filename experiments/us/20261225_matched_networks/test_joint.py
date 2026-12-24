"""Check the matched analysis before opening the last verification panel."""

import numpy as np
import pandas as pd
import pytest
from networks import COHORTS, AREAS, ALL, metadata, paths, n_days
from joint import CORE, DAILY, TERMS, assess, report, mix, summarize_windows, common
from synthesis import build, verify_prior_windows
from test_score_calendar import synthetic
from pacific_lock import released


def test_counts_dates_identity():
    d = metadata()
    assert len(d) == 608 and d.nearest_km.min() > 5 and len(AREAS) == 9
    assert n_days(2020) == 276 and n_days(2017) == 275
    f = mix(COHORTS, "regions")
    for k, r in enumerate(AREAS):
        assert np.isclose(sum(w for w, (_, reg) in zip(f, COHORTS) if reg == r), 1 / 9)
        w = mix(COHORTS, r)
        assert np.isclose(w.sum(), 1)
        assert sum(v for v, (_, reg) in zip(w, COHORTS) if reg == r) == 0
    assert np.count_nonzero(mix(COHORTS, "pacific")) == 4


def test_matched_loss_and_weights():
    x = synthetic()
    rng = np.random.default_rng(351)
    p = {k: x.pred("season").copy() for k in ALL}
    for k in ("split", "gru", "persistence"):
        p[k] += rng.standard_normal(p[k].shape)
    p["short"][..., :7] += rng.standard_normal(p["short"][..., :7].shape)
    p["week_west"][..., :7] = p["split"][..., :7]
    a, b, w, d, t = assess(x, p, "cpu", reps=43)
    assert b.shape == (43, len(a)) and len(a) == 424
    for k, e in [("short", 30), ("week_west", 90)]:
        u = t.loc[(t.model == k) & (t.endpoint == f"D1-{e}")]
        assert len(u) == 1
        assert np.isclose(u.total.iloc[0], u.early_self.iloc[0] + u.early_cross.iloc[0])
    s = pd.concat(
        [
            w.assign(study=k, region=r, year=2017, rmse=w.rmse + i)
            for i, (k, r) in enumerate(COHORTS)
        ]
    )
    q = summarize_windows(s)
    for pop in ("lists", "regions", "pacific"):
        a = q[q.population == pop].set_index(["endpoint", "model"]).sort_index()
        g = w.set_index(["endpoint", "model"]).sort_index()
        expect = mix(COHORTS, pop) @ np.arange(11)
        np.testing.assert_allclose(a.rmse, g.rmse + expect)


def test_contrasts_and_joint_geography():
    rng = np.random.default_rng(3535)
    n = len(CORE + DAILY + TERMS)
    a = rng.normal(size=(11, 9, n))
    b = a[:, :, None, :] + rng.normal(size=(11, 9, 67, n))
    z, r, c = common(a, b, COHORTS, "regions")
    assert c.shape == (9, 9, n)
    np.testing.assert_allclose(c.mean(0), z, atol=1e-12)
    assert r.shape == (9, 67, n)
    table, seq, omit, held = report(a, b)
    assert (
        len(table) == 3 * (n + 4)
        and len(seq) == 12
        and len(omit) == (9 + 3) * len(CORE)
    )
    for idx, (base, arm, label) in enumerate(CORE):
        s = table.query(
            "family=='windows' and mode=='combined' and baseline==@base and model==@arm and endpoint==@label"
        )
        np.testing.assert_allclose(s.gain.iloc[0], z[:, idx].mean())
        if base == "season" and label in held and arm == "short":
            assert s.gain.iloc[0] == pytest.approx(
                np.mean(a[:, :, idx], axis=1) @ mix(COHORTS, "regions")
            )
    assert set(held) == {"D1-30", "D1-90"}


def test_unchanged_resolved_panels():
    # Earlier releases only. There is no need to access new target values for this test.
    for task, reg, year in [("transfer", "west", 2018), ("calendar", "nordic", 2025)]:
        p = build(task, reg, year)
        q = paths(p.case, task)
        a, b, w, d, t = assess(p, q, "cpu", reps=31)
        assert len(a) == len(CORE + DAILY + TERMS)
        n, delta = verify_prior_windows(task, reg, year, w)
        assert n >= 28 and delta < 1e-8


def test_guard_fails_before_pacific_release(monkeypatch):
    from pacific_lock import HERE

    monkeypatch.setattr("pacific_lock.PRIVATE", HERE / "nonexistent_no_release")
    with pytest.raises(RuntimeError):
        released()
