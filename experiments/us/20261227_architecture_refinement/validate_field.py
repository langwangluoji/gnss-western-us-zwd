"""GPU diagnostics after the scoring audit. Use one study family per call."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch as t
import holes
from audit_runs import BASE, check
from scores import HERE, WORK, read, digest, table, dump
from direction import Direction, ARMS
from local_read import LocalRead
from reuse import original


def build(tag, seed):
    if tag == "111":
        folder = BASE / f"111_{seed}"
        net = original.Experiment("111")
    else:
        folder = WORK / f"{tag}_{seed}"
        net = Direction(tag) if tag in ARMS else LocalRead(tag)
    assert digest(folder / "final.pt") == read(folder / "receipt.json")["weights"]
    net.load_state_dict(t.load(folder / "final.pt", map_location="cpu", weights_only=True))
    return net.cuda().eval()


@t.no_grad()
def cost(net, args):
    # Synchronous single-issue latency, after moving all inputs to the device.
    for _ in range(8):
        net(*args)
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(40):
        tic = perf_counter()
        net(*args)
        t.cuda.synchronize()
        ms.append(1000 * (perf_counter() - tic))
    return dict(parameters=sum(v.numel() for v in net.parameters()),
                peak_MiB=t.cuda.max_memory_allocated() / 2**20,
                median_ms=np.median(ms), p90_ms=np.quantile(ms, .9))


def overhead(tags, out):
    layout, ts, x, g, q, _, _ = next(holes.panels())
    args = tuple(t.as_tensor(v, device="cuda") for v in (
        x[:1].astype("f"), g[None].astype("f"), q[None].astype("f"),
        np.ones((1, len(g)), bool), ts[:1].astype("i8")))
    rows = []
    for seed, order in [(17, tags), (42, tags[::-1])]:
        for tag in order:
            model = build(tag, seed)
            rows.append(dict(model=tag, seed=seed, layout=layout, issue=ts[0], **cost(model, args)))
            del model
            t.cuda.empty_cache()
    table(out / "latency.csv", pd.DataFrame(rows))
    dump(out / "latency.json", dict(
        program=digest(Path(__file__)), gpu=t.cuda.get_device_name(), torch=str(t.__version__),
        condition="182 references, 223 queries, batch 1, FP32 with TF32 products. One 2019 issue. "
                  "8 warmups then 40 host-to-CUDA-synchronization calls per fit. Reversed order "
                  "for seed 42. Peak allocated tensor memory includes model state. Excludes disk and input transfer."))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["A", "B"])
    args = p.parse_args()
    check(args.phase, True)
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = True
    tags = ["111"] + list(read(WORK / f"lock_{args.phase}.json")["checks"])
    out = HERE / f"results_{args.phase}"
    holes.run(tags, out, build)
    # Measured hardware timings are not deterministic; preserve the first run.
    if not (out / "latency.csv").exists():
        overhead(tags, out)
