import numpy as np
import torch as t
import pytest
from scipy.special import softmax

from world import (
    layout,
    draw,
    GAPS,
    LAYOUTS,
    MEAN,
    blocks,
    conditional,
    reports,
    difference,
)
from motion import evidence, expand, make, MotionRead, BACKBONES


def example():
    g = layout(117, "open", "block")
    b = draw(g, [331, 117], 4)
    return expand(
        t.tensor(b.obs),
        t.tensor(g.xy).float().repeat(4, 1, 1),
        t.tensor(g.q).float().repeat(4, 1, 1),
        t.tensor(b.issue),
    )


def test_masks():
    for k in range(8):
        for name in LAYOUTS:
            a, b = [layout(k, name, gap) for gap in GAPS]
            assert np.array_equal(a.xy, b.xy)
            assert np.array_equal(a.q, b.q)
            for axis in (0, 1):
                assert np.array_equal(a.mask.sum(axis), b.mask.sum(axis))
            assert np.array_equal(
                a.mask[:, ::-1].argmax(-1), b.mask[:, ::-1].argmax(-1)
            )
            assert not np.array_equal(a.mask, b.mask)
    g, h = [layout(33, "open", m) for m in GAPS]
    a, b = (draw(grid, [712], 8) for grid in (g, h))
    both = g.mask & h.mask
    assert np.array_equal(a.obs[:, both], b.obs[:, both])
    assert np.array_equal(a.target, b.target)
    assert a.sign.sum() == 0
    assert np.array_equal(a.issue[::2], a.issue[1::2])


def test_conditional_matches_direct_solve():
    for geo, gap in (
        ("line", "block"),
        ("open", "now"),
        ("narrow", "spread"),
        ("open", "single"),
    ):
        g = layout(66, geo, gap)
        data = draw(g, [3214], 8)
        y = reports(g, data.obs)
        p, a, b, mu, lin, fp, fm, fl = conditional(g, data.obs)
        c, d, u = blocks(g)
        np.testing.assert_allclose(
            a.reshape(len(y), -1), y @ np.linalg.solve(c, d.T), atol=1e-8
        )
        v = u - d @ np.linalg.solve(c, d.T)
        delta = difference(np.eye(56).reshape(8, 7, 56).transpose(2, 0, 1)).reshape(
            56, 28
        )
        np.testing.assert_allclose(
            (delta.T @ v @ delta).diagonal(), fp.dvar.ravel(), atol=1e-8
        )
        if geo != "narrow":
            np.testing.assert_allclose(p, 0.5, atol=1e-12)
            np.testing.assert_allclose(mu, lin, atol=1e-9)
        if geo == "line":
            np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1e-9)
            assert np.linalg.norm(a[:, 2:] - b[:, 2:]) > 1
        if geo == "narrow":
            assert np.abs(p - 0.5).mean() > 1e-5
        with pytest.raises(ValueError):
            conditional(g, np.nan_to_num(data.obs))


def test_evidence_algebra():
    x, g, q, act, issue = example()
    v = x[:, :16, -13:]
    xy = g[:, :16, :2] * 1000
    e = evidence(v, xy)
    assert e.norm() > 0.001
    t.testing.assert_close(e, -evidence(v.flip(-1), xy))
    t.testing.assert_close(e, -evidence(v, -xy))
    t.testing.assert_close(e, evidence(-v, xy))
    t.testing.assert_close(e, evidence(v + 5, xy), atol=1e-5, rtol=1e-5)
    t.testing.assert_close(e, evidence(v.flip(1), xy.flip(1)))
    v = v.clone()
    v[:, :, :-1] = float("nan")
    assert not evidence(v, xy).any()
    # A single pulse observed at station 0 first and at station 1 later.
    v = t.zeros(1, 2, 13)
    v[0, 0, 4] = 20
    v[0, 1, 5] = 20
    assert evidence(v, t.tensor([[[0.0, 0.0], [90.0, 0.0]]]))[0, 0, 0] > 0


@pytest.mark.parametrize("axes", [1, 2])
def test_read_indexing_and_softmax(axes):
    x, g, q, active, issue = example()
    r = MotionRead("signed", axes)
    r.capture = True
    r.projection.data.fill_(1)
    level = x.new_zeros(4, 8, 7)
    a = r(x, g, q, active, level)
    e = r.even.clone()
    d = r.unit.clone()
    gate = r.gate.clone()
    t.testing.assert_close(a, e + (gate[..., None] * d).mean(2))
    p = t.randperm(64)
    t.testing.assert_close(
        a, r(x[:, p], g[:, p], q, active[:, p], level), atol=5e-6, rtol=5e-6
    )
    t.testing.assert_close(a, r(x, -g, -q, active, level))
    assert not r(x, g, q, active & False, level + 23).any()
    reference = np.zeros((axes, 2, 7))
    for u in range(axes):
        for h in (0, 6):
            i, k = np.nonzero(np.isfinite(x[1, :16, -13:].numpy()))
            obs = x[1, i, -13 + k].numpy()
            dx = (g[1, i, :2] - q[1, 3, :2]).numpy() * 1000
            for j, s in enumerate((1, -1)):
                adv = dx.copy()
                adv[:, u] += s * 18 * (12 - k + h)
                w = softmax(-(adv**2).sum(1) / (2 * 45**2) - (12 - k) / 4)
                reference[u, j, h] = w @ ((obs - MEAN) / 45)
            assert float(d[1, 3, u, h]) == pytest.approx(
                0.5 * (reference[u, 0, h] - reference[u, 1, h]), abs=1e-5
            )
    for h in (0, 6):
        assert float(e[1, 3, h]) == pytest.approx(reference[:, :, h].mean(), abs=1e-5)
    assert not t.isnan(a).any()


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("axes", [1, 2])
def test_zero_projection_isolation_and_gradients(backbone, axes):
    x, g, q, active, issue = example()
    args = x, g, q, active, issue
    t.manual_seed(17)
    ref = make(backbone, "native", axes)
    t.manual_seed(17)
    m = make(backbone, "signed", axes)
    t.manual_seed(17)
    u = make(backbone, "unsigned", axes)
    t.testing.assert_close(m.state_dict(), u.state_dict(), rtol=0, atol=0)
    t.testing.assert_close(m.base.state_dict(), ref.state_dict(), rtol=0, atol=0)
    assert sum(p.numel() for p in m.motion.parameters()) == 17
    with t.no_grad():
        t.testing.assert_close(ref(*args), m(*args), rtol=0, atol=0)
    m(*args)[0].square().mean().backward()
    assert m.motion.projection.grad.abs().sum(1).min() > 0
    m.motion.projection.data.fill_(0.2)
    m.zero_grad()
    truth = m(*args)
    truth[0].square().mean().backward()
    assert m.motion.coef.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    dirty = x.masked_fill(~active.unsqueeze(-1), 500)
    t.testing.assert_close(
        m(dirty, *args[1:], t.randn(4, 8, 168)), truth, rtol=0, atol=0
    )
