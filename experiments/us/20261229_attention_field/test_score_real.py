"""CPU-only scorer tests. These do not use the observational archive."""
import numpy as np
import pandas as pd
import pytest

import score_real as sr
import score_verify as verify


def test_gap_and_age_are_not_interchangeable():
    mask = np.ones((4, 25), bool)
    mask[0, 2:6] = False
    mask[1, 2:9:2] = False
    mask[2, :5] = False
    mask[3] = False
    age, missing, gap = sr.availability(mask)
    np.testing.assert_array_equal(age, [0, 0, 5, 25])
    np.testing.assert_array_equal(missing, [4, 4, 4, 24])
    np.testing.assert_array_equal(gap, [4, 1, 4, 24])


def test_changes_keep_the_same_issue_support():
    truth = np.tile(np.arange(7, dtype=float), (3, 2, 1))
    truth[0, 0, 0] = np.nan
    err = np.full_like(truth, 2)
    err[0, 0, 6] = 1000  # No paired baseline for that event.
    last = list(sr.changes(err, truth))[-1]
    assert last["n"] == 5 and last["stations"] == 2
    assert last["initial"] == last["forecast"] == 2
    assert last["change"] == 0 and last["persistence"] == 4
    assert last["vs_persistence"] == -2


def test_separate_temporal_persistence_and_change():
    truth = np.tile(np.arange(7, dtype=float), (2, 3, 1))
    err = -truth
    for row in sr.changes(err, truth):
        assert row["change"] == row["lead"]
        assert row["forecast"] == row["persistence"] == row["lead"]


def test_interaction_order_and_six_comparisons():
    v = dict(zip(sr.MODELS, [4.0, 7.0, 3.8, 3.5, 6.2, 4.5]))
    delta = sr.contrasts(v)
    assert len(delta) == 6
    np.testing.assert_allclose(delta["interaction"], -1.4)
    assert delta["attention_D-111"] == .5
    assert delta["111_D-111"] == -.5


def test_independent_aggregate_validation_and_tamper_detection():
    rng = np.random.default_rng(3)
    data = pd.DataFrame(rng.uniform(2, 4, size=(4097, 6)), columns=sr.MODELS)
    data["attention_D"] = data.attention_C
    by_seed = {s: data.iloc[s].to_dict() for s in sr.SEEDS}
    ci = sr.intervals({m: data[m].to_numpy() for m in sr.MODELS}, by_seed, True)
    verify.verify_family(data, ci, by_seed)
    assert np.isnan(ci[ci.name == "attention_D-attention_C"].sim_hi.iloc[0])
    ci.loc[ci.name == "interaction", "estimate"] += 1e-3
    with pytest.raises(AssertionError):
        verify.verify_family(data, ci, by_seed)


def test_replication_is_distinct_from_adoption():
    means = pd.DataFrame({"model": sr.MODELS, "density": 20, "now": [5, 6, 5, 4.96, 6, 5.5]})
    ci = pd.DataFrame(dict(name=list(sr.FAMILY), estimate=-.04, sim_hi=-.01, sampling="two_way",
                           endpoint="now", delta17=-.05, delta42=-.03))
    ci = pd.concat([ci, ci.assign(endpoint="future", estimate=0.01)], ignore_index=True)
    selection = sr.decisions(ci, means)
    assert selection["both"] and selection["selected"] == "111"
    ci.loc[(ci.name == "111_D-111") & (ci.endpoint == "now"), "estimate"] = -.11
    ci.loc[(ci.name == "111_D-111_C") & (ci.endpoint == "now"), "delta17"] = .01
    selection = sr.decisions(ci, means)
    assert not selection["both"] and selection["selected"] == "111_D"
    ci.loc[(ci.name == "111_D-111") & (ci.endpoint == "future"), "estimate"] = .051
    assert sr.decisions(ci, means)["selected"] == "111"


def test_exact_replay_needed():
    receipts, controls = {}, []
    for model in sr.MODELS[:2]:
        for seed in sr.SEEDS:
            tag = f"{model}_{seed}"
            receipts[tag] = dict(dev=tag, weights=tag)
            controls.append(dict(backbone=model, seed=seed, errors=tag, weights=tag, exact=True, max_mm=0))
    sr.validate_replay(dict(controls=controls), receipts)
    controls[-1]["max_mm"] = 1e-6
    with pytest.raises(ValueError, match="Invalid replay"):
        sr.validate_replay(dict(controls=controls), receipts)
    with pytest.raises(ValueError, match="Incomplete"):
        sr.validate_replay(dict(controls=controls[:-1]), receipts)


def test_unpaired_schedule_or_initialization_rejected(monkeypatch):
    monkeypatch.setattr(sr, "digest", lambda p: p.name)
    sources = {f: f for f in sr.TRAINING}
    sources.update(replay="replay.json", core="core")
    lock = dict(steps=26000, seeds=[17, 42], sources=sources, schedules={}, starts={})
    receipts, controls = {}, []
    for base in sr.MODELS[:2]:
        for seed in sr.SEEDS:
            schedule = str(seed)
            init = f"{base}_{seed}"
            lock["schedules"][str(seed)] = schedule
            lock["starts"][init] = dict(augmented=init)
            controls.append(dict(backbone=base, seed=seed, schedule=schedule))
            for variant in ("C", "D"):
                receipts[f"{base}_{variant}_{seed}"] = dict(initial=init, schedule=schedule)
    replay = dict(controls=controls, core="core")
    sr.validate_pairing(lock, replay, receipts)
    key = "attention_D_42"
    for field in ("initial", "schedule"):
        altered = receipts | {key: receipts[key] | {field: "changed"}}
        with pytest.raises(ValueError, match="Unpaired"):
            sr.validate_pairing(lock, replay, altered)
    sources["score_design.json"] = "changed"
    with pytest.raises(ValueError, match="Training inputs"):
        sr.validate_pairing(lock, replay, receipts)


def test_strata_average_by_layout_not_record_count():
    rows = [dict(seed=s, layout=i, model="111", density=20, group="age", bin=0,
                 sites=9, n=10**i, macro=float(i)) for s in sr.SEEDS for i in range(3)]
    a = sr.group_means(rows).iloc[0]
    assert a["macro"] == 1 and a["records"] == 111 and a["layouts"] == 3
