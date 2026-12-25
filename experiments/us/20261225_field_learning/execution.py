"""Equivalence checks and inference-only timing on a fixed reference layout.

All comparisons exclude disk reads, observation processing and parameter loading.
Execution on CUDA must be benchmarked in a separate process after training.
"""

import argparse
import platform
from time import perf_counter
import numpy as np
import pandas as pd
import torch as t
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel, SDPBackend

from domain import inputs, HERE, STORE, WORK, digest, dump, read, table
from catalog import ADAPTERS, SEEDS
from architecture import example, apply, make
from inference_graph import PairedField, CurrentAttention
from predict import load

NEW = {"111": PairedField, "continued": PairedField, "attention": CurrentAttention}


def values(out):
    return out[0] * 45 + 80, *out[2]


def maximum(before, after):
    return np.array([(a - b).abs().max().item() for a, b in zip(before, after)])


def checks():
    t.manual_seed(661)
    results = {}
    for tag in ("111", "attention"):
        ref = make(tag).eval()
        opt = NEW[tag](ref).eval()
        output = []
        grad = []
        for i in (45, 129):
            args = example(i, b=2, m=79, n=17)
            x, g, q, active, time = args
            active[:, -5:] = False
            if i == 45:
                x[0, :, -168:] = float("nan")
                x[1, :, :-24] = float("nan")
            x.requires_grad_(True)
            projection = t.randn(2, 17, 7)
            pair = []
            derivatives = []
            for network in (ref, opt):
                out = values(network(*args))
                derivatives.append(t.autograd.grad((out[0] * projection).sum(), x)[0])
                pair.append([a.detach() for a in out])
            assert t.isfinite(derivatives[0]).all() and t.isfinite(derivatives[1]).all()
            assert not t.count_nonzero(derivatives[1].masked_select(~x.isfinite()))
            assert not t.count_nonzero(derivatives[1].masked_select(~active[..., None]))
            output.append(maximum(*pair))
            grad.append((derivatives[0] - derivatives[1]).abs().max().item())
            idx = t.randperm(q.shape[1])
            pos = t.randperm(g.shape[1])
            with t.no_grad():
                b = values(opt(x[:, pos], g[:, pos], q[:, idx], active[:, pos], time))
                output.append(maximum([v[:, idx] for v in pair[0]], b))
                c = values(opt(x, g, q[:, idx[:2]], active, time))
                output.append(maximum([v[:, idx[:2]] for v in pair[0]], c))
                d = values(
                    opt(x.masked_fill(~active[..., None], 541.0), g, q, active, time)
                )
                output.append(maximum(pair[0], d))
        results[tag] = dict(
            output_max=np.max(output, axis=0).tolist(), gradient_max=max(grad)
        )
        print("artificial", tag, results[tag], flush=True)
        assert np.max(output) < 0.002 and max(grad) < 0.0002
    return results


def batches(sample, indices, batch=2, device="cpu"):
    z = t.as_tensor(sample["z"], dtype=t.float32, device=device)
    g = t.as_tensor(sample["g"], dtype=t.float32, device=device)
    q = t.as_tensor(sample["q"], dtype=t.float32, device=device)
    offsets = t.arange(-336, 1, device=device) - int(sample["start"])
    h = t.as_tensor(sample["ts"][indices], device=device, dtype=t.long)
    for rows in h.split(batch):
        x = z[rows[:, None] + offsets].transpose(1, 2).contiguous()
        geo = g.expand(len(rows), -1, -1)
        query = q.expand(len(rows), -1, -1)
        yield x, geo, query, t.ones(geo.shape[:2], dtype=t.bool, device=device), rows


@t.inference_mode()
def verify(sample, device, smoke):
    report = []
    indices = np.arange(0, len(sample["ts"]), 40)
    if smoke:
        indices = indices[:2]
    for tag, cls in NEW.items():
        for seed in SEEDS:
            model, w = load(tag, seed, device)
            folded = cls(model).eval()
            errors = []
            for args in batches(sample, indices, device=device):
                base = values(model(*args))
                actual = values(folded(*args))
                errors.append(maximum(base, actual))
            maxerr = np.max(errors, axis=0)
            print(device, tag, seed, maxerr, flush=True)
            assert (maxerr < np.array([0.005, 0.005, 0.0005, 0.0005])).all()
            report.append(
                dict(
                    device=device,
                    model=tag,
                    seed=seed,
                    n=len(indices),
                    weights=w,
                    mean_mm=maxerr[0],
                    sd_mm=maxerr[1],
                    memory=maxerr[2],
                    factor=maxerr[3],
                )
            )
    return report


def dense_operations(sample):
    enable = t.backends.mkldnn.enabled
    t.backends.mkldnn.enabled = False
    t.backends.mha.set_fastpath_enabled(False)
    results = []
    args = next(batches(sample, [13]))
    for tag, cls in NEW.items():
        ref, w = load(tag, 17, "cpu")
        opt = cls(ref).eval()
        for name, model in (("original", ref), ("reduced", opt)):
            with (
                t.no_grad(),
                sdpa_kernel(SDPBackend.MATH),
                FlopCounterMode(display=False) as counter,
            ):
                model(*args)
            results.append(
                dict(
                    model=tag,
                    version=name,
                    parameters=sum(x.numel() for x in model.parameters()),
                    flop=int(counter.get_total_flops()),
                )
            )
    t.backends.mkldnn.enabled = enable
    t.backends.mha.set_fastpath_enabled(True)
    return results


@t.inference_mode()
def benchmark(sample, device, smoke):
    results = []
    n = 3 if smoke else 30
    for batch in ([1] if smoke else [1, 4]):
        # The same deterministic masks and values are supplied in every run.
        idx = np.arange(7, 7 + 103 * batch, 103)
        args = next(batches(sample, idx, batch, device))
        for name in (*ADAPTERS, "attention", "111"):
            ref, w = load(name, 17, device)
            networks = {"original": ref}
            if name in NEW:
                networks["reduced"] = NEW[name](ref).eval()
            runtime = {k: [] for k in networks}
            for j in range(n + 5):
                items = list(networks.items())
                for version, model in (items if j % 2 else items[::-1]):
                    if device == "cuda":
                        t.cuda.synchronize()
                    start = perf_counter()
                    x = apply(model, name, args)
                    if device == "cuda":
                        t.cuda.synchronize()
                    elapsed = perf_counter() - start
                    if j >= 5:
                        runtime[version].append(elapsed * 1000 / batch)
                    assert t.isfinite(x[0]).all()
                    del x
            for version, data in runtime.items():
                low, median, high = np.quantile(data, [0.1, 0.5, 0.9])
                rows = dict(
                    model=name,
                    version=version,
                    batch=batch,
                    device=device,
                    runs=n,
                    median_ms=median,
                    p10_ms=low,
                    p90_ms=high,
                    seed=17,
                )
                results.append(rows)
                print("eager", name, version, batch, round(median, 3), flush=True)
    return results


def run(device, smoke):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    sample = inputs()
    before = checks() if device == "cpu" else {}
    operations = dense_operations(sample) if device == "cpu" else []
    profile = verify(sample, device, smoke)
    speed = benchmark(sample, device, smoke)
    if smoke:
        return
    if operations:
        table(HERE / "reduced_cost.csv", pd.DataFrame(operations))
    table(HERE / f"execution_{device}.csv", pd.DataFrame(speed))
    dump(
        HERE / f"execution_{device}.json",
        dict(
            torch=str(t.__version__),
            threads=1,
            tf32=False,
            platform=platform.machine(),
            unit=t.cuda.get_device_name() if device == "cuda" else platform.processor(),
            controls=before,
            verification=profile,
            reference=read(HERE / "reference_snapshot.json")["packed"],
            schedule="One origin in every 40 for equivalence. Eager timing at fixed issue indices 7,110,213,316, truncated to the batch size. Alternate order with five warmups then thirty evaluations per version. Milliseconds per issue.",
            scope="Excludes storage access, input assembly, copying and covariance postprocessing. Full network versus reduced inference for the same trained checkpoint. CPU single-thread timing was collected on a computer with GPU training in progress. Treat as illustrative and hardware-specific.",
            core=digest(WORK / "core/wet_field.py"),
            program=digest(HERE / "execution.py"),
            implementation=digest(HERE / "inference_graph.py"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    run(options.device, options.smoke)
