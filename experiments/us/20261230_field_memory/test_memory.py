"""Tests run on synthetic fixtures and lightweight released tables, without checkpoints."""
from itertools import combinations

import numpy as np
import pytest
import torch

import diagnostics
import memory_fields as mf
import rate_probe as rp
import resolution
import slot_probe as sp


def test_roles_and_covariance():
    groups = [set(ids) for ids in [*mf.GROUPS.values(), range(22000, 22096), range(22096, 22144),
                                  rp.EVAL, range(30000, 30096)]]
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
    m, x = mf.probe("M", "cal", 64)
    g, xg = mf.probe("G", "cal", 64)
    np.testing.assert_array_equal(x, xg)
    np.testing.assert_array_equal(x[:, 0], -x[:, 1])
    np.testing.assert_array_equal(x[1::2, 2], -x[::2, 2])
    assert not np.array_equal(m, g)
    loc = mf.world.spacetime(mf.world.layout(21100, "open", "block").xy[:4], mf.world.HOURS)
    np.testing.assert_allclose(np.mean(mf.covariance(loc, "M"), 0), mf.covariance(loc, "G")[0])
    for law in mf.LAWS:
        for cov in mf.covariance(loc, law):
            assert np.linalg.eigvalsh(cov).min() > -1e-7


@pytest.mark.parametrize("arch", ["transformer", "graph"])
def test_causal_readout(arch):
    torch.manual_seed(1)
    net = sp.Readout(arch).eval()
    qnet = rp.RateReader(arch).eval()
    v = torch.randn(12, 2)
    geo = torch.randn(12, 2)
    seen = torch.tensor([[True, False]]*len(v))
    rate = torch.arange(len(v)) % 5
    hidden = v.clone()
    hidden[:, 1] = float("nan")
    with torch.no_grad():
        torch.testing.assert_close(net(v, geo, seen), net(hidden, geo, seen))
        torch.testing.assert_close(qnet(v, geo, seen, rate), qnet(hidden, geo, seen, rate))
        torch.testing.assert_close(net(v, geo, seen), -net(-v, geo, seen))
        torch.testing.assert_close(qnet(v, geo, seen, rate), -qnet(-v, geo, seen, rate))
        assert not net(v, geo, seen).isnan().any()
    # Writer does not receive any measurements or labels.
    locations = torch.tensor([[-1., 1., -2.], [-1., 1., 2.]])
    bit = torch.tensor([0, 4])
    blind = rp.rank_inputs(locations, bit, False)
    aware = rp.rank_inputs(locations, bit, True)
    torch.testing.assert_close(blind[0], blind[1])
    assert not torch.equal(aware[0], aware[1])


def test_only_legal_rate_information():
    x = torch.linspace(-6, 6, 20000).reshape(-1, 1)
    c = rp.codebook(x)
    for k in range(4):
        assert len(c[:, k].unique()) == 2 ** (k+1)
    assert torch.equal(c[:, 4], x)
    torch.testing.assert_close(c[:, :4], -c.flip(0)[:, :4])


def test_schedule_and_schur():
    coords, h, a, masks, y, _ = resolution.schedule(22096, "open", "spread")
    assert len(resolution.SLOTS) == 220
    assert np.all(coords[h, 2] <= -2) and np.all(coords[a, 2] == -1)
    assert np.all(coords[np.ravel(masks), 2] == 0)
    assert np.array_equal(np.unique(masks, return_counts=True)[1], np.full(12, 8))
    k = mf.covariance(coords, "G")[0]
    i = np.arange(y[0])
    k[i, i] += 9
    known = np.r_[h, masks[3]]
    risk = resolution.costs(k, known, a, y)
    for idx in (0, 86, 219):
        keep = np.r_[known, a[resolution.SLOTS[idx]]]
        cross = k[np.ix_(keep, y)]
        loss = k[np.ix_(y, y)] - cross.T @ np.linalg.solve(k[np.ix_(keep, keep)], cross)
        np.testing.assert_allclose(risk[idx], loss.diagonal().mean(), rtol=1e-11)
    assert risk[-1] <= min(risk[:-2]) <= max(risk[:-2]) <= risk[-2]


def test_network_optimization_and_early_gate():
    table = diagnostics.read("network_units")
    assert len(table) == 48*2*2*5
    for (_, _), group in table.groupby(["template", "gap"]):
        assert group.groupby("policy").sites.nunique().max() == 1
        x = group[group.reader == "G_linear"].set_index("policy").loc[["E", "P", "R"]]
        assert x.no_B.E <= x.no_B.min()+1e-8
        assert x.with_B.R <= x.with_B.min()+1e-8
        assert (x.no_B+x.with_B).P <= (x.no_B+x.with_B).min()+1e-8
    assert diagnostics.read("conditional").J.max() < 0


def test_frozen_summaries_and_paired_rates():
    diagnostics.verify()
    u = diagnostics.read("rate_units")
    assert len(u) == 96*5*4
    assert u.groupby(["law", "arch", "template"]).score_blind.nunique().max() == 1
    assert u.groupby(["law", "template", "rate"]).oracle_near.nunique().max() == 1
    q = diagnostics.read("precision_units")
    assert q.error.max() < 1e-7
    assert q.groupby(["law", "template", "bits"]).no_B.nunique().max() == 1
    assert np.all(diagnostics.regret(q).blind_floor > 0)
    bounds = diagnostics.reader_intervals()
    const = bounds.status == "constant"
    assert const.sum() == 6
    assert np.all(bounds[const].point == 0)
    assert bounds[const].low.isna().all()
    assert np.all(bounds[(bounds.metric == "delta_no_B_pct") & ~const].high > 1)


def test_paired_control_draws():
    tab = diagnostics.read("readout_units")
    for law in mf.LAWS:
        reference = diagnostics.read("conditional")
        row = reference[(reference.template == 21200) & (reference.gap == "block")
                        & (reference.law == law)].iloc[0]
        np.testing.assert_allclose(mf.grid_probe(law, 21200, "open", "block", 1024),
                                   [row.R00, row.R01, row.R10, row.R11, row.J], atol=1e-6)
    x = tab[(tab.law == "M") & tab.policy.isin(["P", "R", "E_raw", "near_B"])]
    assert np.all(x.near_rate == 1)
    assert x.groupby(["model", "template"]).with_B.nunique().max() == 1
