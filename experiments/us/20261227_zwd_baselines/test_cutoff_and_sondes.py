"""Checks on archived tie metadata, and the two secondary sounding families."""
import json
import numpy as np
import pandas as pd
import pytest

import cutoff_ties as ties


def test_equal_distances(monkeypatch, tmp_path):
    # Two identical positions, observed together and separately.
    dx = np.arange(27, dtype=float)[None, :]
    dx[0, 24] = dx[0, 23]
    masks = np.ones((2, 27), bool)
    masks[0, 24] = False
    monkeypatch.setattr(ties, "HERE", tmp_path)
    ties.record("synthetic", dx, masks)
    lookup = ties.restore("synthetic", dx, masks)
    assert list(lookup) == [1]
    row, low, high, chosen = lookup[1][0]
    assert row == 0 and (low, high) == (23, 24)
    ids = np.arange(24)[None, :]
    ids[0, -1] = low if chosen == high else high
    ties.apply_ties(ids, 1, lookup, np.eye(27))
    assert ids[0, -1] == chosen
    masks[0, 26] = False
    with pytest.raises(ValueError):
        ties.restore("synthetic", dx, masks)


def test_tie_record_lengths():
    for n in ["gnss", "sounding"]:
        meta = json.loads((ties.HERE / f"{n}_ties.json").read_bytes())
        assert len(bytes.fromhex(meta["packed_big_endian"])) == (meta["ties"] + 7) // 8


@pytest.mark.parametrize("minimum,sites,count", [(1,19,39438), (120,16,39318)])
def test_paired_sounding_corrections(minimum, sites, count):
    ci = pd.read_csv(ties.HERE / "sounding_residual.csv")
    x = ci.loc[ci.minimum.eq(minimum)].set_index("name", verify_integrity=True)
    assert (x.sites.eq(sites) & x.launches.eq(count) & x.valid_draws.eq(4096)).all()
    first = pd.read_csv(ties.HERE / "sounding_intervals.csv")
    ref = first.loc[first.minimum.eq(minimum) & first["sample"].eq("all")]
    for name in ("111", "kriging", "gpt3", "saas_gpt3", "saas_surface"):
        keys = ["estimate","lo","hi"]
        np.testing.assert_allclose(x.loc[name, keys],ref.set_index("name").loc[name,keys].to_numpy(float))
    simultaneous = x[x.critical.notna()]
    assert len(simultaneous) == 4 and simultaneous.critical.nunique() == 1
    for name, row in x.iterrows():
        if "-" in name:
            a,b = name.split("-")
            assert row.estimate == pytest.approx(x.loc[a,"estimate"]-x.loc[b,"estimate"], abs=1e-8)
        if pd.notna(row.critical):
            np.testing.assert_allclose([row.sim_lo,row.sim_hi],
                                       row.estimate + row.critical*row.se*np.array([-1,1]))
    intervals = simultaneous.loc[["111-gpt3_an_ok","111-gpt3_saas_ok"]]
    assert ((intervals.sim_lo < 0) & (intervals.sim_hi > 0)).all()
