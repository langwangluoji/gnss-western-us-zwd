"""Budgeting uses elapsed times alone, leaving the original full tests intact."""

from itertools import product
import numpy as np
import pandas as pd
import pytest
from domain import read
import replicate as full
from replicate_capacity import (
    Panel,
    PANELS,
    timing,
    choose,
    elapsed,
    QUEUES,
    FILE,
    active,
)
from replicate_scores import split, factorial_scores, augment
from resampling import ENDPOINTS, FACTORIAL, PRIMARY, Macro, Blocks, differences
from catalog import contrasts


def test_all_subsets():
    all_jobs = set(full.experiments())
    assert Panel(46).jobs == tuple(full.experiments())
    for size in PANELS:
        p = Panel(size)
        members = set(p.jobs)
        assert len(members) == size and members <= all_jobs
        assert not any(full.uses_archive(*r) for r in members)
        assert all((tag, s, s) in members for tag, s in product(full.LOSS, full.ORDER))
        for tag, init, order in ((k, *v) for k, v in product(p.arch, p.cells)):
            assert full.uses_archive(tag, init, order) == (
                (tag, init, order) not in members
            )
        for i in range(size + 1):
            early, late = p.assignment([i, size - i])
            assert set(early).isdisjoint(late) and set(early + late) == members
        if size >= 20:
            assert set(p.arch) >= set(("111", "110", "011", "101", "attention"))
        assert (set(FACTORIAL) <= set(p.arch)) == (size >= 28)
    assert len(PRIMARY) == 6 and len(FACTORIAL) == 8
    with pytest.raises(ValueError):
        Panel(23)


def test_only_times():
    log0 = "Sat Dec 26 06:00:01 2026 route_edge 17 1000 5.2 [60.0 245.] 70.35"
    log1 = log0.replace("5.2 [60.0 245.]", "-1.3 [15.7 1e6]")
    assert elapsed(log0, QUEUES["route_fit"]) == elapsed(log1, QUEUES["route_fit"])
    logs = [log0.replace(" 1000 ", f" {j}000 ") for j in range(1, 24)]
    row = timing(logs, "route_fit")
    assert row["seconds_per_thousand"] == [70.35] * 20
    assert row["completed_thousands"] == 23 and row["outstanding_thousands"] == 185
    with pytest.raises(ValueError):
        timing(logs + logs[-1:], "route_fit")

    def project(v):
        settings = [
            dict(outstanding_thousands=n, seconds_per_thousand=[v] * 20)
            for n in [86, 142]
        ]
        return choose(9 + 50 / 60, settings)

    assert project(38)["count"] == 46
    assert project(66)["count"] == 28
    assert project(76)["count"] == 24
    assert project(76)["assigned"] == [13, 11]
    assert project(81)["count"] == 22
    for v in range(24, 86):
        a = project(v)
        assert sum(a["assigned"]) == a["count"]
        assert all(j <= lim for j, lim in zip(a["assigned"], a["capacity"]))


def test_square():
    c = split([[3, 8], [2, 1]])
    assert c["ss_total"] == 29 and c["ss_init"] == 16 and c["ss_order"] == 4
    assert c["ss_residual"] == 9 and c["archived"] == 2
    v = {"111": 5, "101": 6, "011": 3, "001": 7, "000": 12, "110": 3, "attention": 4}
    a = augment(v)
    assert a["GQ_given_H"] == 3 and a["111-000"] == -7 and a["111-110"] == 2
    assert "G" not in a and "H" not in a and "Q" not in a
    assert "GQH" in augment(dict(v, **{"010": 7, "100": 2}))


def test_scoring_retains_diagonal():
    rng = np.random.default_rng(21456)
    ts = np.arange(130) * 24
    y = rng.normal(0.0, 1.0, (len(ts), 13, 7))
    q = rng.normal(0, 0.2, (13, 8))

    def loader(tag, seed, order):
        key = sum((j + 1) * ord(x) for j, x in enumerate(tag))
        return np.random.default_rng([key, seed, order]).normal(size=y.shape)

    diag = {}
    for s in full.ORDER:
        b = Macro(Blocks(ts, q, draws=20), np.isfinite(y), 120)
        mean = {k: b.evaluate(loader(k, s, s) - y)[0, 0, 0] for k in full.ARCH}
        diag[s] = {**mean, **differences(mean, contrasts())}
    for size in (20, 22, 24, 28, 46):
        panel = Panel(size)
        raw, var, stats = factorial_scores(ts, q, y, loader, draws=20, panel=panel)
        assert len(var) == len(stats) and stats.valid_draws.min() == 20
        assert set(raw["init"]) == set(panel.initial)
        for s in full.ORDER:
            table = raw[(raw.init == s) & (raw.order == s)].set_index("model")
            ref = pd.DataFrame.from_dict(diag[s], orient="index", columns=ENDPOINTS)
            ref.loc["GQ_given_H"] = ref.loc["111-101"] - ref.loc["011-001"]
            ref.loc["111-000"] = ref.loc["111"] - ref.loc["000"]
            np.testing.assert_allclose(
                table[ENDPOINTS], ref.loc[table.index], atol=1e-11
            )


def test_published_roster():
    if FILE.exists():
        from replicate_subset import selected

        record = read(FILE)
        jobs = []
        for worker in (0, 1):
            queue = []
            for slot in (0, 1):
                entries = selected(worker, slot)
                assert all(j[2] == full.ORDER[slot] for j in entries)
                queue.extend(entries)
            assert len(queue) == record["allocation"]["assigned"][worker]
            jobs.extend(queue)
        assert tuple(jobs) == active().jobs
