import numpy as np
import pytest
import torch
from pair_read import design, pairs, moments, make, ARMS
import motion
from world import draw


def example(mask):
    g = design(31, "open", mask)
    b = draw(g, [902], 8)
    x = torch.tensor(b.obs, dtype=torch.float64)
    xy = torch.tensor(g.xy).expand(len(x), -1, -1)
    return g, b, x, xy


def test_orientation_and_quadratic_form():
    g, b, x, xy = example("staggered3")
    p = pairs(x, xy)
    np.testing.assert_allclose(p[:, :, 0].abs().sum().item() > 0, True)
    direct, _ = moments(g, b)
    np.testing.assert_allclose(p[:, 0].numpy(), direct, atol=1.0e-10)
    torch.testing.assert_close(motion.evidence(x, xy), torch.zeros_like(p))
    torch.testing.assert_close(p, -pairs(x.flip(-1), xy))
    torch.testing.assert_close(p, -pairs(x, -xy))
    torch.testing.assert_close(p, pairs(x.flip(1), xy.flip(1)))
    s = x + torch.arange(16, dtype=x.dtype)[None, :, None] * 22
    torch.testing.assert_close(p, pairs(s, xy))
    torch.testing.assert_close(pairs(x * float("nan"), xy), torch.zeros_like(p))


def test_full_history_nesting():
    _, _, x, xy = example("spread")
    x = x.nan_to_num()
    torch.testing.assert_close(motion.evidence(x, xy), pairs(x, xy))


@pytest.mark.parametrize("backbone", motion.BACKBONES)
def test_init_and_gradients(backbone):
    torch.set_num_threads(1)
    g, b, x, xy = example("staggered3")
    args = motion.expand(
        x.float(),
        xy.float(),
        torch.tensor(g.q, dtype=torch.float32).expand(len(x), -1, -1),
        torch.tensor(b.issue),
    )
    for arm in ARMS:
        torch.manual_seed(83)
        net = make(backbone, arm).eval()
        with torch.no_grad():
            mu = net(*args)[0]
            if arm == "native":
                origin = mu
            torch.testing.assert_close(mu, origin, rtol=0, atol=0)
        if arm != "pair_S":
            continue
        with torch.no_grad():
            net.motion.projection[1].fill_(1.0)
        fn = motion.evidence
        out = net(*args)[0]
        assert fn is motion.evidence and not torch.equal(out, origin)
        out.square().sum().backward()
        grad = net.motion.coef.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        v, stat, query, active, issue = args
        v = v.clone()
        v[:, 16:] = 99999
        torch.testing.assert_close(net(v, stat, query, active, issue)[0], out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backbone", motion.BACKBONES)
def test_cuda_replay_on_staggered_inputs(backbone, monkeypatch):
    import test_graph_capture as capture

    monkeypatch.setattr(capture, "make", lambda b, _: make(b, "pair_S"))
    monkeypatch.setattr(capture, "layout", lambda k, g, _: design(k, g, "staggered3"))
    capture.test_graph_matches_eager(backbone)
