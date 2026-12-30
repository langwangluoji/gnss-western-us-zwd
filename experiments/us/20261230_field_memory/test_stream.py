"""Bounded-memory structural tests, including evicted identities and negative paths."""
from itertools import permutations

import numpy as np
import pytest

from stream import EVENT, RebuildRequired, Round, ledger, records, verify


def test_persistent_state_and_all_partitions():
    rows = verify()
    assert len(rows) == 6 and sum(x["identical"] for x in rows) == 36
    for r in rows:
        assert r["actual_bytes"] <= r["total_cap"] < r["full_bytes"]
        assert r["total_cap"] - r["actual_bytes"] < 8
        assert r["used"] == r["slots"]
        assert r["max_abs_float32"] == r["max_abs_float64"] == 0


def test_ties_and_singletons_against_full_sort():
    batch = np.array([(i, 100, 1, 1.0) for i in range(16)], dtype=EVENT)
    c = Round(16, 13, 100, 8)
    for event in batch[::-1]:
        c.ingest(np.array([event], dtype=EVENT))
    np.testing.assert_array_equal(c.retained()["key"], np.arange(7)*13)
    assert np.count_nonzero(c.state["versions"]) == 16
    assert c.state["moments"][:, 0].sum() == 16
    before = c.state.tobytes()
    c.ingest(batch[12:])  # records no longer present in top-k
    assert c.state.tobytes() == before


def test_chunk_order_against_raw_records():
    batch = records(16, 13, 1000, 71)
    keys = batch["source"]*13 + (1000-batch["hour"])
    expected = sorted(range(len(batch)),
                      key=lambda i: (-round(abs(float(batch[i]["value"]))*256)
                                     + 1000-int(batch[i]["hour"]), keys[i]))
    for chunks in permutations(np.array_split(batch, 3)):
        obj = Round(16, 13, 1000, 8)
        for block in chunks:
            obj.ingest(block)
        np.testing.assert_array_equal(obj.retained()["key"], keys[expected[:7]])
        np.testing.assert_array_equal(obj.retained()["value"], batch["value"][expected[:7]])


def test_merge_tree_and_overlap_refusal():
    batch = records(16, 13, 1000, 123)
    base = Round(16, 13, 1000, 8)
    base.ingest(batch)
    target = base.state.tobytes()
    parts = [Round(16, 13, 1000, 8) for _ in range(4)]
    for r, chunk in zip(parts, np.array_split(batch, 4), strict=True):
        r.ingest(chunk)
    parts[1].merge_disjoint(parts[3])
    parts[2].merge_disjoint(parts[0])
    parts[2].merge_disjoint(parts[1])
    assert parts[2].state.tobytes() == target
    with pytest.raises(RebuildRequired, match="overlap"):
        base.merge_disjoint(parts[3])
    with pytest.raises(RebuildRequired, match="different"):
        base.merge_disjoint(Round(16, 13, 1000, 4))
    assert base.state.tobytes() == target


def test_revisions_expiry_and_bad_data_leave_state_intact():
    r = Round(16, 13, 100, 8)
    r.ingest(np.array([(1, 100, 1, 0.25)], dtype=EVENT))
    checkpoint = r.state.tobytes()
    for entry in [(0, 101, 1, 0), (0, 87, 1, 0), (1, 100, 2, 1)]:
        with pytest.raises(RebuildRequired):
            r.ingest(np.array([(2, 100, 1, 0), entry], dtype=EVENT))
    for entry in [(-1, 100, 1, 0), (16, 100, 1, 0), (0, 100, 0, 0),
                  (2, 100, 65536, 0), (1, 100, 1, np.nan), (3, 100, 1, 1001)]:
        with pytest.raises(ValueError):
            r.ingest(np.array([entry], dtype=EVENT))
    with pytest.raises(RebuildRequired, match="competing"):
        r.ingest(np.array([(2, 100, 1, 0), (2, 100, 2, 0)], dtype=EVENT))
    r.advance(100)
    with pytest.raises(RebuildRequired):
        r.advance(101)
    assert r.state.tobytes() == checkpoint


def test_no_slots_and_infeasible_budget():
    c = Round(8, 12, 100, 8)
    c.ingest(records(8, 12, 100, 1))
    assert len(c.retained()) == 0
    assert np.isfinite(c.probe(np.float32)).all()
    with pytest.raises(ValueError, match="summary"):
        ledger(1, 1, 8)
    with pytest.raises(ValueError, match="range"):
        ledger(100_000, 100_000, 8)
