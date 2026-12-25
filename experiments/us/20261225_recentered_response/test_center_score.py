"""Complete artificial assessment and forecast-vintage protection."""

import numpy as np
import pandas as pd
import pytest

from center_frame import REGIONS, PERIOD, U, PUB, STORE, origins
from center_issue import METHODS, material, folder, validate
from center_score import (
    Panel,
    draws,
    consistency,
    annual_results,
    report,
    decide,
    SPANS,
    COLS,
)
from center_outcomes import observed


def example(reg, y):
    g = np.random.default_rng(y + REGIONS.index(reg))
    n = len(origins(y))
    truth = g.uniform(0.0, 70.0, (n + 90, 4))
    truth[1:155, 2] = np.nan
    truth[5:225, 3] = np.nan
    p = {k: g.uniform(0.0, 70.0, (n, 4, 90)) for k in METHODS}
    for k in ("mean_L", "center_L", "L", "blend_L", "offset_L"):
        p[k][..., 7:] = p["S"][..., 7:]
    p["blend"][..., 7:30] = p["S"][..., 7:30]
    p["blend"][..., :7] = p["blend_L"][..., :7]
    return Panel(reg, truth, p, g.normal(size=(4, 2)))


def test_masks_and_rmse():
    a = example("west", 2023)
    d = a.scores()
    p, s = draws(a, 2023, reps=43)
    consistency(d, p)
    assert d.sites.max() == 3 and d.sites.min() >= 2
    assert s.shape == (len(SPANS), 43, len(COLS))
    q = COLS.index(("fitted", "D8-30", "S", "blend"))
    assert p[q] == 0.0 and np.all(s[..., q] == 0.0)
    z = pd.concat(
        [d.assign(region=r, year=y) for r in REGIONS for y in PERIOD], ignore_index=True
    )
    g = annual_results(z)
    assert g.available.min() == 1 and g.planned.max() == 21
    assert (g.available == g.planned).all()


def test_joint():
    g = np.random.default_rng(14)
    sim = g.normal(0.0, 0.02, (8, 3, len(SPANS), 37, len(COLS)))
    pts = np.ones((8, 3, len(COLS)))
    d = report(pts, sim + 1.0)
    rules = decide(d)
    assert len(rules) == 8 and rules.joint.all()
    pts[-1] = -8.0
    assert decide(report(pts, sim + pts[:, :, None, None, :])).joint.all()
    pts[0:3, 0:3, :] = 0.0
    d = report(pts, sim + pts[:, :, None, None, :])
    assert d[(d.region == "mean") & (d.period == "2019-25")].positive.max() == 4
    assert not decide(d).joint.any()


@pytest.mark.skipif(PUB.exists(), reason="closed period only")
def test_refusal():
    if not (U / "center_lock.py").exists():
        pytest.skip("guard not yet defined")
    with pytest.raises(RuntimeError):
        observed("west", 2024)


@pytest.mark.skipif(
    not (folder("west", 2019) / "record.json").exists(), reason="local files required"
)
def test_late_controls():
    for y, r in [(2019, "west"), (2025, "east"), (2026, "japan")]:
        d, info, meta = material(r, y)
        validate(d, y, r)
        assert meta["history"]["zero_error"] < 1.0e-10
        assert np.array_equal(d["L"][..., 7:], d["S"][..., 7:])
        assert np.array_equal(d["blend"][..., 7:30], d["S"][..., 7:30])
