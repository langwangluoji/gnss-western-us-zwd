"""Batch-one cost of the terminal models, including a repeated shared read.

Run after real_train.py train. This stage uses real reference reports and
target geometry. It neither scores predictions nor reads new labels.
"""

import gc
from time import perf_counter

import numpy as np
import torch as t
from torch.utils.flop_counter import FlopCounterMode

from real_models import ARMS, BACKBONES, HERE, make

QUERIES = (1, 64, 223)
VARIANTS = ("base", "C", "C_repeat", "D")
WARM = 8


def panel(obs):
    name = next(k for k in obs.layouts if k.endswith("_0.2"))
    ids = obs.gpu(obs.sp["layouts"][name])
    times = obs.orig[obs.cfg["monitor_indices"]]
    assert len(ids) == 182 and len(obs.d) == 223
    assert len(np.unique(times)) == len(times) == 48
    assert 429528 <= times.min() <= times.max() < 438288
    hours = obs.gpu(times)
    x = obs.read_history(hours[:, None, None] - int(obs.hours[0]), ids[:, None])
    assert x.shape == (48, 182, 337)
    active = t.ones_like(x[:1, :, 0], dtype=t.bool)
    g = obs.g[ids].unsqueeze(0)
    q = obs.d.unsqueeze(0)
    return name, [(v, g, q, active, h) for v, h in zip(x.split(1), hours.split(1))]


def network(r, backbone, variant, seed):
    mode = "C" if variant == "C_repeat" else variant
    net = make(backbone, mode)
    folder = (
        r.original(backbone, seed)
        if mode == "base"
        else r.DEST / f"{backbone}_{mode}_{seed}"
    )
    net.load_state_dict(
        t.load(folder / "final.pt", map_location="cpu", weights_only=True)
    )
    if variant == "C_repeat":
        net.history_read.repeat_shared = True
    return net.cuda().eval()


def order(seed, i):
    tags = VARIANTS if seed == 17 else VARIANTS[::-1]
    k = i % len(tags)
    return tags[k:] + tags[:k]


@t.no_grad()
def latency(r, b, seed, cases):
    nets = {v: network(r, b, v, seed) for v in VARIANTS}
    timing = {v: [] for v in VARIANTS}
    max_diff = 0.0
    for i in range(-WARM, len(cases)):
        args = cases[i]
        outputs = {}
        for v in order(seed, i):
            t.cuda.synchronize()
            start = perf_counter()
            outputs[v] = nets[v](*args)
            t.cuda.synchronize()
            ms = 1000 * (perf_counter() - start)
            if i >= 0:
                timing[v].append(ms)
        assert t.stack([o[0] for o in outputs.values()]).isfinite().all()
        t.testing.assert_close(outputs["C"], outputs["C_repeat"], rtol=1e-5, atol=2e-6)
        diff = (outputs["C"][0] - outputs["C_repeat"][0]).abs().max()
        max_diff = max(max_diff, float(diff * 45))
        del outputs
    return timing, max_diff


@t.no_grad()
def profile(r, b, v, seed, cases):
    # Only one loaded model. Inputs, reference data and the historical data loader
    # are already resident and excluded from the reported allocation.
    gc.collect()
    base = t.cuda.memory_allocated()
    t.cuda.reset_peak_memory_stats()
    net = network(r, b, v, seed)
    for args in cases:
        net(*args)
    t.cuda.synchronize()
    peak = t.cuda.max_memory_allocated() - base
    assert peak > 0
    with FlopCounterMode(display=False) as ops:
        net(*cases[0])
    return dict(
        parameters=sum(p.numel() for p in net.parameters()),
        peak_MiB=peak / (2**20),
        counted_flops=ops.get_total_flops(),
    )


def verify(r):
    schedules = r.verify_replay()
    lock = r.DEST / "lock.json"
    record = r.read(lock)
    assert record["sources"]["replay"] == r.sha(r.REPLAY)
    assert record["sources"]["real_models.py"] == r.sha(HERE / "real_models.py")
    weights = {}
    for seed in r.SEEDS:
        for b in BACKBONES:
            weights[f"{b}_{seed}"] = r.control_info(b, seed)["weights"]
        for arm in ARMS:
            folder = r.DEST / f"{arm}_{seed}"
            item = r.validate_archive(folder, r.N, r.sha(lock))
            assert (item["arm"], item["seed"], item["schedule"]) == (
                arm,
                seed,
                schedules[seed],
            )
            weights[folder.name] = item["weights"]
    return dict(
        lock=r.sha(lock),
        weights=weights,
        script=r.sha(HERE / "real_cost.py"),
        gpu=t.cuda.get_device_name(),
        torch=str(t.__version__),
    )


def main():
    import real_replay as r

    sources = verify(r)
    target = r.DEST / "cost.json"
    raw = r.DEST / "cost_samples.json"
    if target.exists():
        previous = r.read(target)
        assert previous["sources"] == sources and previous["samples"] == r.sha(raw)
        return
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    layout, panel_cases = panel(r.j.obs)
    samples, rows = [], []
    for seed in r.SEEDS:
        for b in BACKBONES:
            for n in QUERIES:
                cases = [(x, g, q[:, :n], m, h) for x, g, q, m, h in panel_cases]
                ms, diff = latency(r, b, seed, cases)
                for v in VARIANTS:
                    key = dict(seed=seed, backbone=b, variant=v, queries=n)
                    row = dict(
                        **key,
                        **profile(r, b, v, seed, cases),
                        median_ms=float(np.median(ms[v])),
                        p90_ms=float(np.quantile(ms[v], 0.9)),
                    )
                    if v == "C_repeat":
                        row["max_delta_vs_C_mm"] = diff
                    rows.append(row)
                    samples.append(dict(**key, ms=ms[v]))
                    print(row, flush=True)
    assert len(rows) == len(samples) == 48
    r.write(raw, samples)
    r.write(
        target,
        dict(
            sources=sources,
            rows=rows,
            samples=r.sha(raw),
            layout=layout,
            references=182,
            origins=len(panel_cases),
            warmups=WARM,
            protocol="Batch 1, FP32 with TF32, 337 historical reference hours, first n target "
            "coordinates, all seven leads. Each latency is synchronized wall time for one "
            "complete forward pass. Rotate the four variants by origin and reverse for seed 42. "
            "C_repeat uses identical C weights but computes the shared distribution at each "
            "query and lead. Independent peak allocated MiB includes one model and activations "
            "above preloaded inputs. FlopCounterMode counts supported operations at one origin "
            "and excludes unsupported operations such as indexing and sorting.",
        ),
    )


if __name__ == "__main__":
    main()
