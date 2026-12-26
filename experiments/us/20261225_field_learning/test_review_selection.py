"""Small numerical and archive checks for the 2019 ranking sensitivity."""
import numpy as np
import pandas as pd

from domain import HERE
from review_selection import compare


def test_sign_ranks_and_joint_cutoff():
    rng = np.random.default_rng(3001)
    panel = {}
    for d in (10, 20):
        ref = rng.normal(10.0, 1.0, size=257)
        panel[d, "111"] = ref
        for tag, delta in [("better", -0.1), ("worse", 0.3)]:
            panel[d, tag] = ref + delta + np.r_[0, rng.normal(0, 0.05, size=256)]
    ci = compare(panel)
    assert ci.critical.nunique() == 1
    for _, group in ci.groupby("density"):
        assert list(group.model) == ["better", "111", "worse"]
        assert list(group["rank"]) == [1, 2, 3]
        ng = group[group.model != "111"]
        np.testing.assert_allclose(ng.estimate, [-0.1, 0.3])
        np.testing.assert_allclose(ng.sim_hi - ng.estimate, ng.critical*ng.se)


def test_2019_archive():
    full = pd.read_csv(HERE / "review_selection.csv", dtype={"model": str})
    raw = pd.read_csv(HERE / "development_means.csv", dtype={"model": str})
    assert len(full) == 117 and full.valid_draws.notna().sum() == 114
    assert full.critical.nunique() == 1
    for density, d in full.groupby("density"):
        assert d.model.nunique() == len(d) == 39
        assert d.now.is_monotonic_increasing
        assert (d["rank"] == d.now.rank(method="min")).all()
        sub = d.merge(raw[raw.density == density], on="model", validate="one_to_one")
        assert len(sub) == 35
        np.testing.assert_allclose(sub.now_x, sub.now_y, atol=1e-9)
    ci = pd.read_csv(HERE / "development_ci.csv")
    for row in ci[(ci.sampling == "two_way") & (ci.endpoint == "now") & (ci.name == "full_relative-111")].itertuples():
        result = full[(full.density == row.density) & (full.model == "full_relative")].iloc[0]
        np.testing.assert_allclose(result[["estimate","lo","hi"]].values.astype(float), [row.estimate,row.lo,row.hi],atol=1e-9)
