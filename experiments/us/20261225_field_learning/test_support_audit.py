import numpy as np
import pandas as pd
from support_audit import PREFIX, read, digest, profiles


def test_dimensions():
    X = np.array([[1.0, 2.0, 0.5, 0.3, -0.4, 0.6, -0.1, 0.9]])
    values = profiles(X)
    for key, expected in zip(values, [1500, 5, 300, -100, 450]):
        np.testing.assert_allclose(values[key], [expected])


def test_preverification_coverage():
    a = read(PREFIX / "audit.json")
    for k in ("static.csv", "coverage.csv"):
        assert digest(PREFIX / k) == a["hashes"][k]
    d = pd.read_csv(PREFIX / "coverage.csv")
    f, m = d.iloc[0], d.iloc[1:]
    assert len(m) == 22
    assert f.issues == m.issues.sum() == 2676
    assert f.proposals == m.proposals.sum() == 2676 * a["queries"]
    for col in ["interior_fraction", "local_gap_fraction", "nearest_observed"]:
        np.testing.assert_allclose(f[col], np.average(m[col], weights=m.issues))
    assert a["fit"] == a["checked_headers"] == a["before_reserved"] - a["reserved"]
    assert a["northern_queries"] + a["southern_queries"] == a["queries"]
    assert f["all"] <= f.reports_min <= f.reports_max <= f.ever <= a["members"]
