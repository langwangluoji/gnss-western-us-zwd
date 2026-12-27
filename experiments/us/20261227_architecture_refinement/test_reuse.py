import pytest
import torch as t

from reuse import Cached111, original

t.set_num_threads(1)


def sequence():
    t.manual_seed(27)
    x = 80 + 25 * t.randn(2, 75, 340)
    x[t.rand_like(x) < 0.25] = t.nan
    x[:, 0] = t.nan
    x[:, 0, 337] = 99.0  # Newly reporting station in a previously empty slot.
    x[:, 1] = t.nan
    x[:, 1, 169] = 70.0  # Last report about to leave the 168-hour window.
    x[:, :, 338] = t.nan
    g = t.randn(2, 75, 8) * 0.2
    q = t.randn(2, 5, 8) * 0.2
    active = t.ones(2, 75, dtype=t.bool)
    active[:, -6:] = False
    issue = t.tensor([420000, 421000])
    return [(x[..., i:i+337], g, q, active, issue + i) for i in range(4)]


@t.no_grad()
def test_rolling_exact_and_skips_only_one_encoder():
    frames = sequence()
    ref = original.Experiment("111").eval()
    model = Cached111().eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    calls = []
    for layer in (model.long, model.head):
        layer.register_forward_hook(lambda m, *_: calls.append(m))
    for i, args in enumerate(frames):
        calls.clear()
        expected = ref(*args)
        with t.inference_mode():
            actual = model(*args, reuse=i > 0)
        assert calls.count(model.long) == (1 if i else 2)
        assert calls.count(model.head) == 2
        if i == 0:
            assert model.node_update.count_nonzero()
        for a, b in [(actual, expected), (model.prior, ref.prior),
                     (model.ref_hidden, ref.ref_hidden), (model.penalty, ref.penalty)]:
            t.testing.assert_close(a, b, atol=0, rtol=0)


def test_reject_stale_reuse_and_restart():
    first, second, third, _ = sequence()
    model = Cached111()
    with pytest.raises(RuntimeError, match="eval"):
        model(*first)
    model.eval()
    with pytest.raises(ValueError, match="prior issue"):
        model(*second, reuse=True)
    model(*first)
    with pytest.raises(ValueError, match="consecutive"):
        model(*third, reuse=True)
    with pytest.raises(ValueError, match="batch"):
        model(*(a[:1] for a in second), reuse=True)
    for k in range(4):
        changed = list(second)
        changed[k] = changed[k].clone()
        if k == 0:
            changed[k][0, 0, 0] = 100.0  # Previously missing.
        elif k == 3:
            changed[k][0, 1] = False
        else:
            changed[k][0, 0, 0] += 1.0
        with pytest.raises(ValueError, match="history and layout"):
            model(*changed, reuse=True)
    # Even edits to a shared view of both input windows invalidate reuse.
    first[0][0, 1, 169] += 5.0
    with pytest.raises(ValueError, match="history and layout"):
        model(*second, reuse=True)
    model(*first)
    with t.no_grad():
        model.key.bias.add_(1)
    with pytest.raises(ValueError, match="weights"):
        model(*second, reuse=True)
    model(*second)
    model(*third, reuse=True)
