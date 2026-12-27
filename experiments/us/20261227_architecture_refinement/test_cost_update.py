"""Synthetic CPU agreement with the independent six-lead scoring path."""
import numpy as np
import torch as t

import cost_update as cost
from gain import Increment
from reuse import Cached111, original
from score_update import issue
from test_direction import sample

t.set_num_threads(1)


def setup_models():
    full = original.Experiment("111").eval()
    cache = Cached111().eval()
    cache.load_state_dict(full.state_dict())
    inc = Increment().eval()
    t.nn.init.normal_(inc.local_gain[-1].weight, 0, .2)
    return full, cache, inc


@t.no_grad()
def test_seven_methods_same_as_score_update():
    x, g, q, active, now = sample()
    active.fill_(True)
    x[0, :, -1] = t.nan
    x[1, :3, :-1] = t.nan
    args = x, g, q, active, now
    full, cache, inc = setup_models()
    expected = issue((full, cache, inc), x, g, q, now)
    for tag in cost.TAGS:
        net = cache if tag == "cached" else inc if tag in ("priorC", "covC", "learned") else full
        packet = cost.prepare(tag, net, args)
        pred = cost.update(tag, net, packet, args)
        assert pred.shape == (2, 5, 6)
        t.testing.assert_close(pred*45+80, expected[tag], atol=1e-4, rtol=1e-6)
    assert not t.equal(expected["learned"], expected["covC"])
    for tag, base in (("cov111", "prior111"), ("covC", "priorC"), ("learned", "priorC")):
        t.testing.assert_close(expected[tag][0], expected[base][0], atol=0, rtol=0)


def test_pairing_and_supported_ops(monkeypatch):
    # Exercise the complete scheduler and actual FlopCounterMode on CPU.
    # Stub CUDA counters only; no CPU timings stand in for GPU results.
    args = sample()
    cases = [tuple(a[i:i+1] for a in args) for i in range(2)]
    full, cache, inc = setup_models()
    models = dict(prior111=full, fresh=full, cov111=full, cached=cache,
                  priorC=inc, covC=inc, learned=inc)
    monkeypatch.setattr(cost, "network", lambda tag, seed: models[tag])
    monkeypatch.setattr(cost, "WARM", 1)
    for name in ("synchronize", "reset_peak_memory_stats", "memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(t.cuda, name, lambda: 0)
    frame = cost.timings(42, cases)
    assert len(frame) == len(cases) * len(cost.TAGS)
    assert not frame.duplicated(["model", "index"]).any()
    np.testing.assert_allclose(frame.total_ms, frame.build_ms + frame.update_ms)
    assert (frame.update_ms.eq(0) == frame.model.isin(cost.PRIOR)).all()
    flops = {tag: cost.profile(tag, 42, cases[:1]) for tag in cost.TAGS}
    assert flops["fresh"]["parameters"] == flops["cached"]["parameters"] == 471883
    assert flops["fresh"]["build_flop"] == flops["cached"]["build_flop"]
    assert flops["fresh"]["update_flop"] > flops["cached"]["update_flop"] > 0
    assert flops["learned"]["update_flop"] > flops["covC"]["update_flop"] > 0
    assert not any(flops[tag]["update_flop"] for tag in cost.PRIOR)
