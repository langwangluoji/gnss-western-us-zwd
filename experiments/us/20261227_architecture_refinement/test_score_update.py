"""CPU-only checks on artificial reference histories."""

import score_update as s
from reuse import original
import numpy as np
import torch as t

t.set_num_threads(1)


def test_first_finite_report_in_layout_order():
    y = t.tensor([[t.nan, 1.0, 2.0], [3.0, 4.0, t.nan], [t.nan, t.nan, t.nan]])
    expected = y.clone()
    expected[0, 1] += 40
    expected[1, 0] += 40
    t.testing.assert_close(s.pollute(y), expected, equal_nan=True)
    assert y[1, 0] == 3


def test_exact_roll_and_innovation_causality():
    t.manual_seed(321)
    x = 80 + t.randn(2, 68, 337)
    x[0, 0, :-1] = t.nan
    x[1, :, -1] = t.nan
    g = t.randn(2, 68, 8) / 4
    q = t.randn(2, 4, 8) / 4
    now = t.tensor([430001, 430002])
    model = original.Experiment("111").eval()
    cached = s.Cached111().eval()
    cached.load_state_dict(model.state_dict())
    inc = s.Increment().eval()
    t.nn.init.normal_(inc.local_gain[-1].weight, std=0.1)
    nets = model, cached, inc
    p = s.issue(nets, x, g, q, now)
    assert all(a.shape == (2, 4, 6) and a.isfinite().all() for a in p.values())
    active = t.ones_like(x[..., 0], dtype=t.bool)
    old = t.cat([t.full_like(x[..., :1], t.nan), x[..., :-1]], -1)
    with t.no_grad():
        prior = model(old, g, q, active, now - 1)[0][..., 1:]
        both, _, (sd, _, f) = model(old, g, t.cat([q, g], 1), active, now - 1)
        fresh = model(x, g, q, active, now)[0][..., :6]
    t.testing.assert_close(p["prior111"], prior * 45 + 80, atol=0.0001, rtol=1e-5)
    t.testing.assert_close(p["fresh"], fresh * 45 + 80)
    t.testing.assert_close(p["fresh"], p["cached"], atol=0, rtol=0)
    # Compare cov111 to a dense Gaussian solve in physical units at t.
    n = q.size(1)
    fr = f[0, n:, 1].double()
    corr = fr @ fr.T
    corr.fill_diagonal_(1.0)
    z = (x[0, :, -1].double() - 80 - both[0, n:, 1].double() * 45) / sd[0, n:, 1]
    rhs = fr.T @ t.linalg.solve(corr, z)
    shift = (f[0, :n, 1:].double() @ rhs) * sd[0, :n, 1:]
    t.testing.assert_close(
        p["cov111"][0].double(), p["prior111"][0] + shift, atol=0.0001, rtol=1e-5
    )
    for tag in ("cov111", "covC", "learned"):
        prior = "prior111" if tag == "cov111" else "priorC"
        t.testing.assert_close(p[tag][1], p[prior][1])
        t.testing.assert_close(p[tag + "_bad"][1], p[tag][1])
    x[:, 0, -1] += 40
    changed = s.issue(nets, x, g, q, now)
    for tag in ("prior111", "priorC"):
        t.testing.assert_close(changed[tag], p[tag], atol=0, rtol=0)
    for tag in ("cov111", "covC", "learned"):
        t.testing.assert_close(changed[tag], p[tag + "_bad"])


def test_paired_blocks_preserve_macro_and_leads():
    rng = np.random.default_rng(83)
    blocks = s.Blocks(np.arange(18) * 24 * 3, rng.uniform(-1, 1, (7, 2)), draws=100)
    e = rng.standard_normal((18, 7, 6))
    e[0, 0, 0] = e[3, 5, 2] = np.nan
    e[:, 6] = np.nan
    expected = np.sqrt(np.nanmean(e[:, :6] ** 2, axis=0)).mean(0)
    draws = s.bootstrap(e, blocks)
    np.testing.assert_allclose(draws[0], [expected[0], expected[1:].mean()])
    np.testing.assert_allclose(s.macro(e), np.r_[expected, expected[1:].mean()])
    result = s.intervals(-draws * 0.1)
    np.testing.assert_allclose(result.estimate, -0.1 * draws[0])
    assert (result.valid_draws == 100).all()
    assert result.critical.nunique() == 1
    assert (result.upper95 <= result.sim_hi).all()
