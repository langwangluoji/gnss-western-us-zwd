"""Synthetic checks of the information boundary, turn-over and scores."""

import numpy as np
from probability import NAMES, GRID
from age_effect import carried, laws, surface, AGES, OFFSET
from test_assessment import synthetic


def test_clock_cut_and_fallback():
    rng = np.random.default_rng(350)
    base = np.ones((50, 12, 90))
    raw = rng.uniform(0, 2, (50, 12, 90))
    for d in AGES:
        shifted = carried(raw, base, d)
        for j, t in enumerate(range(OFFSET, 50)):
            expected = base[t].copy()
            if d < 7:
                expected[:, : 7 - d] = raw[t - d, :, d:7]
            np.testing.assert_array_equal(shifted[j], expected)
        altered = raw.copy()
        altered[OFFSET - d + 1 :] = 3.0
        np.testing.assert_array_equal(carried(altered, base, d)[0], shifted[0])
    assert laws("D4", 3)["age"] == ("projection", "D7")
    assert laws("D5", 3)["age"] == ("anchor", "D5")
    assert laws("D1-90", 12)["age"] == ("anchor", "D1-90")


def test_clock_statistics():
    p = synthetic()
    p.f["scale"] = np.full_like(p.y, 5)
    p.values["anchor"] = p.values["c"]
    p.values["project_early"] = p.values["a"].copy()
    p.values["project_early"][..., 7:] = p.values["anchor"][..., 7:]
    grid = np.broadcast_to(GRID - 0.5, (len(NAMES), len(GRID)))
    result, point, draws = surface(
        p, {"projection": {"q": grid}, "anchor": {"q": grid * 3}}
    )
    assert draws.shape == (3999, 2)
    assert len(result) == (9 * 5 + 4 * 2) * 3
    day = {v["law"]: v for v in result if v["delay"] == 12 and v["endpoint"] == "D1"}
    for j, f in enumerate(["crps", "is90"]):
        assert day["age"][f] == day["calendar"][f]
        np.testing.assert_allclose(
            point[j], day["fresh"][f] - day["age"][f], atol=1.0e-8
        )
    assert all(v["sites"] == 8 for v in result)
    assert day["fresh"]["rmse"] == day["age"]["rmse"]
    assert day["fresh"]["width90"] < day["age"]["width90"]
