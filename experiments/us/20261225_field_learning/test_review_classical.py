"""Small, single-thread tests with no archive or model dependencies."""

import numpy as np
import pytest

from review_classical import FAMILY, MODELS, Blocks, Macro, audit, compare, score, solve


def test_vertical_constant_missing_ordinary_and_idw():
    rng = np.random.default_rng(413)
    g = rng.normal(size=(32, 8))
    q = rng.normal(size=(9, 8))
    g[:, 2] = 0.3
    q[:, 2] = np.linspace(-1, 1, len(q))
    obs = np.full((4, len(g)), 83.1)
    obs[0, :8] = np.nan
    obs[1, -2:] = np.nan
    pred, _ = solve(g, q, obs)
    assert audit(g, q, obs, pred) < 1e-9
    lifted = obs[2, 0] * np.exp(np.clip((0.3 - q[:, 2]) * 3000 / 2200, -1, 1))
    for model in MODELS:
        target = np.full_like(lifted, 83.1) if model.endswith("_raw") else lifted
        np.testing.assert_allclose(
            pred[model], np.broadcast_to(target, pred[model].shape)
        )
    obs[0, 8] = np.nan
    with pytest.raises(ValueError, match="24"):
        solve(g, q, obs)


def test_single_lead_matches_original_score_and_mask():
    rng = np.random.default_rng(5167)
    e = rng.normal(size=(92, 23, 7))
    e[1:, 5, 0] = np.nan
    e[:, -1, 0] = np.nan
    e[rng.random(e.shape) < 0.23] = np.nan
    blocks = Blocks(24 * np.arange(len(e)), rng.normal(size=(23, 8)), draws=98)
    original = Macro(blocks, np.isfinite(e), 1).evaluate(e)
    m = Macro(blocks, np.isfinite(e[..., :1]), 1)
    new = score(e[:, :, 0], m)
    np.testing.assert_allclose(new, original[:, :, 0, 0], atol=2e-12, rtol=0)
    changed = e[:, :, 0].copy()
    changed[0, -1] = 12
    with pytest.raises(ValueError, match="mask"):
        score(changed, m)


def test_contrast_order_and_exploratory_family():
    rng = np.random.default_rng(9813)
    scores = {k: rng.normal(size=(141, 2)) for k in ("111", *MODELS)}
    df = compare(scores, 182)
    both = df.loc[df.sampling == "two_way"].set_index("control")
    assert set(both.index[both.sim_lo.notna()]) == set(FAMILY)
    for method in MODELS:
        assert (
            both.loc[method, "estimate"] == scores["111"][0, 0] - scores[method][0, 0]
        )
    assert df.loc[df.sampling == "time", "sim_hi"].isna().all()
    assert "sim_hi" not in compare(scores, 91)
