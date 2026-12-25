"""Independently check the sparse breakdown against a direct station loop."""

import numpy as np
import strata
from test_points import fake


def test_design_and_subgroups(tmp_path, monkeypatch):
    sample, y, lat, reader = fake()
    nt, n = y.shape[:2]
    rng = np.random.default_rng(182)
    r = dict(
        km=rng.uniform(5, 240, (nt, n)),
        dh=rng.normal(0, 500, (nt, n)),
        within100=rng.integers(0, 12, (nt, n)),
        count=rng.integers(133, 147, nt),
        variation=rng.uniform(0, 6, nt),
        interior=rng.random((nt, n)) < 0.9,
        scheduled_nearest_observed=rng.random((nt, n)) < 0.8,
    )
    path = tmp_path / "inputs.npz"
    np.savez(path, **r)
    monkeypatch.setattr(strata, "FILE", path)
    frame = strata.summarize(sample, y, lat, names=("kriging", "111"), reader=reader)
    for _, group in frame.groupby(["group", "model"]):
        assert group.proposed.sum() == nt * n
    for name in ("kriging", "111"):
        result = frame[
            (frame.model == name)
            & (frame.group == "nearest_km")
            & (frame.level == "50-100")
        ].iloc[0]
        ct = 0
        trials = []
        for seed, p in reader(name, lat):
            rmse = []
            total = 0
            for i in range(n):
                mask = np.isfinite(y[:, i, 0])
                if mask.sum() < 120:
                    continue
                use = mask & (r["km"][:, i] >= 50) & (r["km"][:, i] < 100)
                if use.sum() >= 10:
                    total += use.sum()
                    rmse.append(np.mean((p[use, i, 0] - y[use, i, 0]) ** 2) ** 0.5)
            trials.append(np.mean(rmse))
            ct = len(rmse)
        assert result.records0 == total and result.sites0 == ct
        np.testing.assert_allclose(result["now"], np.mean(trials), atol=1e-12)
