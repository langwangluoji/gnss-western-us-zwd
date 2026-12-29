"""CPU-only controlled checks. No station records or trained weights required."""

import unittest

import torch as t

from real_models import BACKBONES, LAGS, HistoryRead, core, make


def inputs(q=9):
    t.manual_seed(2401)
    x = t.randn(2, 69, 337) * 25 + 80
    x.masked_fill_(t.rand_like(x) < 0.15, float("nan"))
    g = t.randn(2, 69, 8) * 0.2
    target = t.randn(2, q, 8) * 0.2
    active = t.ones(2, 69, dtype=t.bool)
    active[:, :8] = False
    x[:, 10, -25:] = float("nan")
    issue = t.tensor([420002, 420023])
    return x, g, target, active, issue


def seeded(b, v):
    t.manual_seed(17)
    return make(b, v)


class TestRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.set_num_threads(2)

    def test_initial_identity_and_gradient(self):
        args = inputs()
        for b in BACKBONES:
            base = seeded(b, "base")
            with t.no_grad():
                original = base(*args)
                previous = base.prior[0].clone() if b == "111" else base.penalty.clone()
            c = seeded(b, "C")
            d = seeded(b, "D")
            t.testing.assert_close(c.state_dict(), d.state_dict(), rtol=0, atol=0)
            for m in (c, d):
                for k, v in base.state_dict().items():
                    t.testing.assert_close(m.state_dict()[k], v, rtol=0, atol=0)
                result = m(*args)
                t.testing.assert_close(result, original, atol=0, rtol=0)
                result[0].square().mean().backward()
                gate = m.history_read.gate
                self.assertGreater(float(gate.grad.abs().sum()), 0)
                m.zero_grad(set_to_none=True)
                with t.no_grad():
                    gate.normal_(0, 0.2)
                alt = m(*args)[0]
                self.assertGreater(float((alt - original[0]).detach().abs().max()), 0)
                t.testing.assert_close(
                    m.prior[0] if b == "111" else m.penalty, previous, atol=0, rtol=0
                )
                alt.square().mean().backward()
                for k, p in m.history_read.named_parameters():
                    self.assertTrue(t.isfinite(p.grad).all(), k)
                    self.assertGreater(float(p.grad.abs().sum()), 0, k)

    @t.no_grad()
    def test_isolation_and_chunking(self):
        x, g, q, active, issue = inputs()
        order = t.randperm(q.size(1))
        for b in BACKBONES:
            for v in ("C", "D"):
                m = seeded(b, v)
                branch = m.history_read
                branch.gate.normal_(0, 0.2)
                args = x, g, q, active, issue
                reference = m(*args)
                dirty = x.masked_fill(~active.unsqueeze(-1), 1e4)
                own = t.randn(2, q.size(1), 337)
                alt = m(dirty, g, q, active, issue, own)
                t.testing.assert_close(alt, reference, atol=0, rtol=0)
                branch.chunk = 3
                branch.capture = True
                t.testing.assert_close(m(*args), reference, atol=1e-6, rtol=1e-5)
                weight = branch.last_weights
                idx = branch.last_indices
                self.assertEqual(tuple(weight.shape), (2, q.size(1), 7, 64, 7))
                self.assertEqual(
                    tuple(branch.last_space.shape),
                    (2, q.size(1), 7, branch.gate.size(0), 64),
                )
                support = x.index_select(-1, x.size(-1) - 1 - t.tensor(LAGS)).isfinite()
                allowed = core.take(support & active.unsqueeze(-1), idx).unsqueeze(2)
                self.assertFalse(weight.masked_select(~allowed).any())
                expected = allowed.any(-1).expand_as(weight[..., 0]).float()
                t.testing.assert_close(weight.sum(-1), expected)
                self.assertTrue((weight.sum(-1) == 0).any())
                if v == "C":
                    t.testing.assert_close(weight, weight[:, :, :1].expand_as(weight))
                else:
                    self.assertGreater(
                        float((weight[:, :, 0] - weight[:, :, -1]).abs().max()), 1e-6
                    )
                p = m(x, g, q[:, order], active, issue)[0]
                t.testing.assert_close(p, reference[0][:, order], atol=2e-6, rtol=1e-5)

    @t.no_grad()
    def test_interventions(self):
        x, g, q, active, issue = inputs()
        x[1] = 165 - x[0]
        g[1], q[1] = g[0], q[0]
        for b in BACKBONES:
            m = seeded(b, "D")
            branch = m.history_read
            branch.capture = True
            branch.gate.normal_(0, 0.2)
            args = x, g, q, active, issue
            ref = m(*args)
            old_space, old_time = branch.last_space, branch.last_weights
            branch.swap = t.tensor([1, 0])
            m(*args)
            t.testing.assert_close(branch.last_weights, old_time.flip(0))
            t.testing.assert_close(branch.last_space, old_space)
            dirty = x.clone()
            dirty[1, :, -1] = float("nan")
            with self.assertRaises(ValueError):
                m(dirty, *args[1:])
            branch.swap = None
            branch.duplicate = (0, 4, True)
            t.testing.assert_close(m(*args), ref, atol=2e-6, rtol=1e-5)
            branch.duplicate = (0, 4)
            m(*args)
            w = old_space[..., 0]
            t.testing.assert_close(branch.last_space[..., 0], 4 * w / (1 + 3 * w))

    @t.no_grad()
    def test_empty_and_stale_history(self):
        x, g, q, active, issue = inputs()
        idx = t.arange(64)[None, None].expand(2, q.size(1), -1)
        spatial = t.rand(2, q.size(1), 7, 8, 64).softmax(-1)
        x[..., -25:] = float("nan")
        for v in ("C", "D"):
            branch = HistoryRead(v, 8)
            branch.gate.fill_(1.0)
            delta = branch(x, g, q, active, issue, idx, spatial)
            self.assertTrue(t.equal(delta, t.zeros_like(delta)))


if __name__ == "__main__":
    unittest.main()
