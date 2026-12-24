"""Isolation, geometric registration and interpretation checks for the follow-up."""

import numpy as np
import pytest
from observations import HERE, REGIONS, frame, keys, references, training_refs
from scipy.spatial.distance import cdist
from switches import switch, weights

from daily import timeidx
from products import FIRST
from state import source


def test_switches_disjoint_context():
    b = np.arange(140).reshape(1, 1, 10, 14)
    t = np.ones((1, 1, 4, 14))
    p = dict(bank=b, tail=t, orig=np.array([200]), density=np.ones((1, 1, 4)))
    q = dict(bank=-b, tail=-t, orig=p["orig"], density=np.zeros_like(p["density"]))
    for mask in range(8):
        v = switch(p, q, mask)
        assert np.array_equal(v["density"], p["density"])
        for j in range(10):
            bit = 1 if j == 0 else (2 if j < 6 else 4)
            src = p if mask & bit else q
            np.testing.assert_array_equal(v["bank"][:, :, j], src["bank"][:, :, j])
        assert np.array_equal(v["tail"], p["tail"] if mask & 1 else q["tail"])


def test_shapley():
    rng = np.random.default_rng(0)
    mse = rng.normal(size=(8, 10))
    damp = weights() @ mse
    np.testing.assert_allclose(damp.sum(0), mse[0] - mse[7])
    fixed = np.repeat(mse[0:1], 8, 0)
    fixed[[1, 3, 5, 7]] -= 3
    np.testing.assert_allclose(
        weights() @ fixed, np.array([[3] * 10, [0] * 10, [0] * 10]), atol=1e-10
    )


def test_sequence_roles():
    a, b, c = [set(keys(k)) for k in ("history", "stream", "target")]
    assert [len(a), len(b), len(c)] == [2464, 1584, 2016]
    assert max(k[2] for k in a) == 2016
    assert min(k[2] for k in b | c) == 2017
    assert {k[1] for k in a | b}.isdisjoint({k[1] for k in c})
    assert not a & b


def test_frames():
    for reg in REGIONS:
        ref = frame(reg, "reference")
        target = frame(reg, "target")
        dist = cdist(target[["x", "y"]], ref[["x", "y"]]) / 1e3
        np.testing.assert_allclose(dist.min(1), target.nearest_km, atol=1.0e-5)
        if reg != "west":
            s = frame(reg, "sonde")
            dist = cdist(s[["x", "y"]], ref[["x", "y"]]) / 1e3
            np.testing.assert_allclose(
                dist[:, dist.min(0) >= 2.0].min(1), s.retained_km, atol=1.0e-5
            )
            assert (s.retained_km >= 2).all()


@pytest.mark.skipif(
    not (
        HERE.parents[2] / "artifacts/ground_field_v2/horizon90/series/references.npz"
    ).is_file(),
    reason="Local source",
)
def test_western_source_agrees_with_original():
    f, z, h = source("ngl", FIRST, 2022)
    for stop in ["2017-01-01", "2021-07-01", "2023-01-01"]:
        r, x, u = (
            training_refs("west") if stop == "2017-01-01" else references("west", stop)
        )
        assert len(x) == timeidx(stop)
        np.testing.assert_array_equal(r.station, f.station)
        np.testing.assert_array_equal(x, z[: len(x)])
        np.testing.assert_array_equal(u, h[: len(x)])
