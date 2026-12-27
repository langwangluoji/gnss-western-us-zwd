"""Matched frozen interventions, exact replays and masked spatial tests on CUDA."""
import argparse

import numpy as np
import pandas as pd
import torch as t

from climate import ARCH, HERE, OUT, Calendar, Seasonal, digest, dump, read, table
from evaluate import calendar_data
from reuse import original
import scores
import holes

BASE = OUT.parent / "field_learning" / "fit"


def transfer(net, state, old):
    missing, extra = net.load_state_dict(state, strict=False)
    if extra or missing != (["strength"] if old else []):
        raise ValueError((missing, extra))
    if old and net.strength.item() != 0.:
        raise ValueError("Expected the reference graph at zero gain")
    return net


def build(tag, seed, cal):
    assert tag in ("111", "gpt3") and seed in scores.SEEDS
    name = f"{tag}_{seed}"
    old = tag == "111"
    src = (BASE if old else OUT) / name
    record = read(src / "receipt.json")
    assert record["lock"] == digest(src.parent / "lock.json")
    assert record["steps"] == 26000 and digest(src / "final.pt") == record["weights"]
    if old:
        history = read(ARCH / "replay.json")["controls"]
        assert next(c for c in history if c["seed"] == seed)["weights"] == record["weights"]
    else:
        trained = read(HERE / "training.json")[name]
        assert trained == dict(record, alpha=trained["alpha"]) and cal is not None
    state = t.load(src / "final.pt", map_location="cpu", weights_only=True)
    if cal is None:
        net = original.Experiment("111")
        net.load_state_dict(state)
    else:
        net = transfer(Seasonal(cal), state, old)
        if not old:
            assert net.gain().item() == trained["alpha"]
    return net.cuda().eval()


def replay_and_toggle(raw):
    from replay import j, inputs, orig, tr
    assert inputs() == read(ARCH / "replay.json")["inputs"]
    cal = Calendar(*raw, "cuda")
    ts, _, y, layouts = scores.dev_data()
    np.testing.assert_array_equal(orig, ts)
    np.testing.assert_array_equal(tr.layouts, layouts)
    rows, matched = [], {}
    for tag, arm, override in (("111", "full", 1.), ("gpt3", "off", 0.)):
        for seed in scores.SEEDS:
            net = build(tag, seed, cal)
            expected, sha = scores.errors(tag, seed, ts, layouts, np.isfinite(y))
            actual = j.obs.evaluate(net, full=True)
            np.testing.assert_array_equal(actual, expected)
            matched[f"{tag}_{seed}"] = sha
            net.override = override
            changed = j.obs.evaluate(net, full=True)
            np.testing.assert_array_equal(np.isfinite(changed), np.isfinite(expected))
            assert not np.isinf(changed).any()
            delta = changed.astype(float) - expected
            for layout, v, base, shift in zip(layouts, scores.direct(changed),
                                              scores.direct(expected), delta):
                rows.append(dict(
                    model=arm, parent=tag, seed=seed, layout=layout,
                    density=round(float(layout.split("_")[-1]) * 100),
                    **dict(zip(scores.ENDPOINTS, v)),
                    change_now=v[0]-base[0], change_future=v[-1]-base[-1],
                    rms_shift_now=np.sqrt(np.nanmean(shift[..., 0]**2))))
            print("exact replay and switch", tag, seed, arm, flush=True)
            del net
    members = pd.DataFrame(rows)
    frame = members.groupby(["model", "density"], as_index=False)[
        scores.ENDPOINTS + ["change_now", "change_future", "rms_shift_now"]].mean()
    print(frame.to_string(index=False), flush=True)
    table(HERE / "interventions.csv", members)
    table(HERE / "intervention_means.csv", frame)
    dump(HERE / "reproduction.json", dict(
        exact_error_arrays=matched, program=digest(__file__),
        lock=digest(HERE / "lock.json"), calendar=read(HERE / "lock.json")["climate"],
        scores="Each frozen intervention minus its own parent. Full uses original 111 "
        "weights at alpha=1. Off uses jointly trained weights at alpha=0. "
        "RMS change in predictions uses valid pairs per member, then averages members."))


def hole_panel(raw):
    cal = Calendar(*raw, "cuda")
    folder = HERE / "holes"
    holes.WORK, holes.HERE = OUT, HERE
    holes.run(["111", "gpt3"], folder,
              lambda tag, seed: build(tag, seed, cal if tag == "gpt3" else None))
    old = ARCH / "results_A"
    assert digest(folder / "hole_support.csv") == digest(old / "hole_support.csv")
    def control(path):
        m = pd.read_csv(path / "hole_members.csv", dtype={"model":str})
        return m[m.model == "111"].set_index(["seed","layout","mask"]).sort_index()
    pd.testing.assert_frame_equal(control(folder), control(old), check_exact=True)


def latency(raw):
    from validate_field import cost
    if (HERE / "latency.csv").exists():
        return
    layout, ts, x, g, q, _, _ = next(holes.panels())
    args = tuple(t.as_tensor(v, device="cuda") for v in (
        x[:1].astype("f"), g[None].astype("f"), q[None].astype("f"),
        np.ones((1, len(g)), bool), ts[:1].astype("i8")))
    rows = []
    for seed, order in [(17, ("111","gpt3")), (42, ("gpt3","111"))]:
        for tag in order:
            net = build(tag, seed, Calendar(*raw,"cuda") if tag == "gpt3" else None)
            rows.append(dict(model=tag, seed=seed, layout=layout, issue=ts[0], **cost(net, args)))
            del net
            t.cuda.empty_cache()
    table(HERE / "latency.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["switch", "holes", "latency"])
    stage = parser.parse_args().stage
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    scores.WORK = OUT
    assert read(HERE / "lock.json") == read(OUT / "lock.json")
    assert t.cuda.get_device_name() == read(HERE / "lock.json")["gpu"]
    {"switch": replay_and_toggle, "holes": hole_panel, "latency": latency}[stage](calendar_data())
