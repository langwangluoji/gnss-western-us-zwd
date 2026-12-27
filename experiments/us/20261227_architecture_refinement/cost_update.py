"""Paired t-1 construction and t report latency, batch one. No target series."""
import gc
import hashlib
from time import perf_counter

import numpy as np
import pandas as pd
import torch as t
from torch.utils.flop_counter import FlopCounterMode

from direction import collect
from gain import Increment, condition
from reuse import Cached111
from scores import HERE, WORK, DATA, CONTRACT, SEEDS, digest, dump, read, table
from validate_field import BASE, build


TAGS = ("prior111", "fresh", "cached", "cov111", "priorC", "covC", "learned")
PRIOR = ("prior111", "priorC")
WARM = 8


def panel():
    cfg = read(CONTRACT)
    ts = np.array(cfg["origins"])[cfg["monitor_indices"]]
    split = cfg["split"]
    layout = next(k for k in split["layouts"] if k.endswith("_0.2"))
    ids = np.asarray(split["layouts"][layout])
    hours = np.load(DATA / "hours.npy")
    assert len(ts) == len(np.unique(ts)) == 48 and 429528 <= ts.min() <= ts.max() < 438288
    assert np.all(np.diff(hours) == 1) and hours[0] <= ts.min()-336 and ts.max() <= hours[-1] < 438288
    assert len(np.unique(ids)) == len(ids) == 182 and np.isin(ids, split["fit"]).all()
    with np.load(DATA / "geometry.npz") as geo:
        g, q = geo["train"][ids], geo["dev"]
    assert len(q) == 223
    obs = np.load(DATA / "train.npy", mmap_mode="r")
    x = obs[(ts-hours[0])[:, None, None] + np.arange(-336, 1), ids[None, :, None], 0]
    tensors = [t.as_tensor(a, device="cuda").float() for a in (x, g[None], q[None])]
    x, g, q = tensors
    active = t.ones(1, len(ids), device="cuda", dtype=t.bool)
    return layout, [(a, g, q, active, h) for a, h in
                    zip(x.split(1), t.as_tensor(ts, dtype=t.long, device="cuda").split(1))]


def network(tag, seed):
    if tag in ("priorC", "covC", "learned"):
        net = Increment()
        folder = WORK / f"increment_{seed}"
    elif tag == "cached":
        net = Cached111()
        folder = BASE / f"111_{seed}"
    else:
        return build("111", seed)
    net.load_state_dict(t.load(folder / "final.pt", map_location="cpu", weights_only=True))
    return net.cuda().eval()


def prepare(tag, net, args):
    x, g, q, active, issue = args
    history = x[..., :-1]
    if tag in ("priorC", "covC", "learned"):
        return net.cache(history, g, q, active, issue)
    coords = t.cat([q, g], 1) if tag == "cov111" else q
    old = t.nn.functional.pad(history, (1, 0), value=t.nan)
    p, _, (s, _, f) = net(old, g, coords, active, issue-1)
    if tag == "cov111":
        n = q.size(1)
        return p[:, :n], s[:, :n], None, f[:, :n], p[:, n:, 1], s[:, n:, 1], f[:, n:, 1]
    return (p,)


def update(tag, net, packet, args):
    if tag in PRIOR:
        return packet[0][..., 1:]
    if tag == "cached":
        return net(*args, reuse=True)[0][..., :6]
    if tag == "fresh":
        return net(*args)[0][..., :6]
    report = args[0][..., -1]
    if tag == "learned":
        return net.assimilate(packet, report)[0]
    assert tag in ("cov111", "covC")
    p, s, _, f, ref, sd, fr = packet[:7]
    valid = args[3] & report.isfinite()
    error = ((report.nan_to_num() - 80) / 45 - ref) * valid
    return p[..., 1:] + condition((s[..., 1:], f[:, :, 1:]), (sd, fr), error, valid)


@t.no_grad()
def timings(seed, cases):
    order = TAGS if seed == SEEDS[0] else TAGS[::-1]
    models = {tag: network(tag, seed) for tag in order}
    rows = []
    for i in range(-WARM, len(cases)):
        args = cases[i % len(cases)]
        outputs = {}
        k = i % len(order)
        for tag in order[k:] + order[:k]:
            net = models[tag]
            t.cuda.synchronize()
            start = perf_counter()
            packet = prepare(tag, net, args)
            t.cuda.synchronize()
            mid = perf_counter()
            outputs[tag] = update(tag, net, packet, args)
            if tag not in PRIOR:
                t.cuda.synchronize()
            end = mid if tag in PRIOR else perf_counter()
            del packet
            if i >= 0:
                rows.append(dict(seed=seed, model=tag, index=i, build_ms=1000*(mid-start),
                                 update_ms=1000*(end-mid), total_ms=1000*(end-start)))
        assert t.stack(list(outputs.values())).isfinite().all()
        t.testing.assert_close(outputs["cached"], outputs["fresh"], atol=0, rtol=0)
    return pd.DataFrame(rows)


@t.no_grad()
def profile(tag, seed, cases):
    # Separate sweep: no other model resident. Subtract preloaded panel storage.
    gc.collect()
    base = t.cuda.memory_allocated()
    net = network(tag, seed)
    build_peak = update_peak = 0
    for args in cases:
        t.cuda.reset_peak_memory_stats()
        packet = prepare(tag, net, args)
        t.cuda.synchronize()
        build_peak = max(build_peak, t.cuda.max_memory_allocated() - base)
        t.cuda.reset_peak_memory_stats()
        out = update(tag, net, packet, args)
        t.cuda.synchronize()
        update_peak = max(update_peak, t.cuda.max_memory_allocated() - base)
        del packet, out
    with FlopCounterMode(display=False) as build_ops:
        packet = prepare(tag, net, cases[0])
    with FlopCounterMode(display=False) as update_ops:
        update(tag, net, packet, cases[0])
    a, b = build_ops.get_total_flops(), update_ops.get_total_flops()
    return dict(parameters=sum(p.numel() for p in net.parameters()),
                build_peak_MiB=build_peak / 2**20, update_peak_MiB=update_peak / 2**20,
                peak_MiB=max(build_peak, update_peak) / 2**20,
                build_flop=a, update_flop=b, total_flop=a+b)


def main():
    lock = WORK / "lock_C.json"
    spec = read(lock)
    assert all(digest(HERE / f) == h for f, h in spec["code"].items())
    assert spec["core"] == hashlib.sha256(collect()).hexdigest()
    weights = {}
    for seed in SEEDS:
        for folder in (BASE / f"111_{seed}", WORK / f"increment_{seed}"):
            rec = read(folder / "receipt.json")
            assert rec["steps"] == 26000 and rec["seed"] == seed
            assert rec["weights"] == digest(folder / "final.pt")
            if folder.parent == WORK:
                assert rec["lock"] == digest(lock)
            weights[folder.name] = rec["weights"]
    out = HERE / "results_C"
    meta = out / "cost_update.json"
    if meta.exists():
        saved = read(meta)
        assert saved["weights"] == weights and saved["lock"] == digest(lock)
        assert all(digest(out / k) == v for k, v in saved["tables"].items())
        return
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    layout, cases = panel()
    samples, stats = [], []
    for seed in SEEDS:
        frame = timings(seed, cases)
        samples.append(frame)
        for tag, data in frame.groupby("model"):
            row = dict(model=tag, seed=seed, layout=layout, n=len(data), **profile(tag, seed, cases))
            for phase in ("build", "update", "total"):
                col = data[phase+"_ms"]
                row[phase+"_median_ms"] = col.median()
                row[phase+"_p90_ms"] = col.quantile(.9)
            stats.append(row)
            print(row, flush=True)
    tables = {"cost_update.csv": pd.DataFrame(stats), "cost_update_samples.csv": pd.concat(samples)}
    for name, df in tables.items():
        table(out / name, df)
    dump(meta, dict(lock=digest(lock), weights=weights, contract=digest(CONTRACT),
         gpu=t.cuda.get_device_name(), torch=str(t.__version__), warmups=WARM,
         tables={k: digest(out / k) for k in tables},
         protocol="First 182-reference layout, 223 queries, FP32 with TF32, batch 1. "
                  "Rotate methods by monitor index and reverse for seed 42. Synchronized wall times. "
                  "Total = paired build at t-1 plus update at t. Fresh includes an original prior build. "
                  "Priors do no update. Cached includes guards. Cached and fresh exactly equal. "
                  "Independent peak allocated MiB per model over all cases, excluding preloaded inputs. "
                  "First case FlopCounterMode, two FLOPs per multiply-add. Unsupported operations "
                  "including fused recurrent kernels, sorting and indexing are omitted."))


if __name__ == "__main__":
    main()
