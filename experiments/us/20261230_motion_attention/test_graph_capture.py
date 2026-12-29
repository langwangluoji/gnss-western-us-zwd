"""Local real GPU check of the synthetic training step, no optimizer update."""

import torch as t
import pytest

from fit_motion import BACKBONES, make, record, step
from world import layout, draw


@pytest.mark.skipif(not t.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", BACKBONES)
def test_graph_matches_eager(kind):
    t.manual_seed(17)
    g = layout(80, "open", "spread")
    b = draw(g, [1245], 4)
    buf = [
        t.tensor(a, device="cuda")
        for a in [b.obs, g.xy, g.q, b.issue, b.target.astype("f4")]
    ]
    buf[1:3] = [a.repeat(4, 1, 1) for a in buf[1:3]]
    net = make(kind, "signed").cuda()
    net.motion.projection.data.fill_(0.15)
    opt = t.optim.AdamW(net.parameters(), lr=3e-4, fused=True)
    graph, values = record(net, opt, buf)
    buf[0].add_(1.5)
    graph.replay()
    captured = [x.clone() for x in values]
    gradients = {
        k: v.grad.clone() for k, v in net.named_parameters() if v.grad is not None
    }
    eager = step(net, opt, buf)
    t.testing.assert_close(tuple(captured), eager, rtol=1e-4, atol=2e-6)
    actual = {k: v.grad for k, v in net.named_parameters() if v.grad is not None}
    t.testing.assert_close(gradients, actual, rtol=1e-3, atol=5e-6)
    assert gradients["motion.coef"].norm() > 0
