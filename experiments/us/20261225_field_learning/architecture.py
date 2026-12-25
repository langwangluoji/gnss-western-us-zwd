"""Executable architecture audit on artificial reference and query records.

Counts of nonzero gradients are probes, not intrinsic model dimensions.
The profiler records supported dense operations, not all floating-point work.
"""

from collections import Counter

import numpy as np
import pandas as pd
import torch as t
from torch.utils.flop_counter import FlopCounterMode
from torch.nn.attention import sdpa_kernel, SDPBackend

from domain import HERE, WORK, table, dump, digest
from inductive import net, Geographic
from predict import Base
from column import Column
from pathway import Pathway
from catalog import ADAPTERS, LADDER, FACTORIAL, PATHS, COLUMNS, SECOND

TAGS = (
    ADAPTERS
    + LADDER
    + ("attention",)
    + FACTORIAL
    + SECOND
    + PATHS
    + ("full_raw", "full_relative", *COLUMNS)
)
DETAIL = ("111", "attention", "cnn", "patch", "stgcn", "wave", "column_adaptive")


def make(tag):
    if tag in ADAPTERS:
        if tag == "cnn":
            return net.CNN()
        if tag == "patch":
            return net.Patch()
        return net.Graph(tag == "wave")
    if tag == "attention":
        return net.AttentionField()
    if tag == "base":
        return Base()
    if tag in LADDER:
        return net.Model(tag)
    if tag in PATHS:
        return Pathway(tag)
    if tag in COLUMNS:
        model = Column(tag)
        if tag == "column_adaptive":
            # The default constant initialization gives its first layer
            # identically zero gradient. Probe a nonconstant setting.
            t.nn.init.normal_(model.scale_model[-1].weight, std=0.02)
        return model
    if tag in ("full_raw", "full_relative"):
        return Geographic(tag)
    return net.Experiment(tag)


def example(seed, b=1, m=182, n=150):
    rng = np.random.default_rng(seed)

    def geo(n):
        a = rng.uniform(-0.75, 0.75, (b, n, 8))
        a[..., 2] = rng.uniform(0.02, 0.75, (b, n))
        a[..., 6] = rng.uniform(-0.3, 0.3, (b, n))
        return t.tensor(a, dtype=t.float32)

    x = rng.gamma(4.0, 20.0, size=(b, m, 337))
    x[rng.random(x.shape) < 0.17] = np.nan
    x[:, :4, -10:] = np.nan
    g, q = geo(m), geo(n)
    hour = t.tensor(rng.integers(420100, 429000, b), dtype=t.long)
    return (t.tensor(x, dtype=t.float32), g, q, t.ones((b, m), dtype=t.bool), hour)


def apply(model, tag, args):
    x, g, q, mask, h = args
    if tag in ADAPTERS:
        return model(x[..., -168:], g, q, mask), None, None
    return model(*args)


def probe(tag, seed):
    """Mean contraction and composite-loss gradient, with two padded examples."""
    t.manual_seed(seed)
    model = make(tag).eval()
    args = example(seed, b=2, m=77, n=14)
    args[3][:, -4:] = False
    p, level, v = apply(model, tag, args)
    assert p.shape == (2, 14, 7) and t.isfinite(p).all()
    labels = t.randn_like(p)
    names, params = zip(*model.named_parameters())
    if tag in ADAPTERS:
        loss = (p - labels).square().mean()
    else:
        objective = (
            sum(
                net.objective(
                    p[i : i + 1],
                    level[i : i + 1],
                    labels[i : i + 1],
                    args[2][i : i + 1],
                    tag,
                )
                for i in range(2)
            )
            * 0.5
        )
        composite = net.marginal if tag == "marginal" else net.composite
        loss = (
            objective + 0.035 * composite(p, v, labels, args[2]) + 0.35 * model.penalty
        )
    gm = t.autograd.grad(
        (p * t.randn_like(p)).sum(), params, allow_unused=True, retain_graph=True
    )
    gl = t.autograd.grad(loss, params, allow_unused=True)

    def on(grad, p):
        if grad is None:
            return np.zeros(p.numel(), bool)
        assert t.isfinite(grad).all()
        return (grad != 0.0).numpy().ravel()

    return {k: (on(a, v), on(b, v)) for k, v, a, b in zip(names, params, gm, gl)}


def static(tag):
    trials = [probe(tag, seed) for seed in (3407, 4026)]
    rows = []
    for key in trials[0]:
        m, l = np.any(np.array([step[key] for step in trials]), axis=0)
        rows.append(
            dict(
                model=tag,
                parameter=key,
                group=key.split(".")[0],
                stored=len(m),
                mean_nonzero=int(m.sum()),
                loss_nonzero=int(l.sum()),
                union_nonzero=int((m | l).sum()),
            )
        )
    return pd.DataFrame(rows)


def shape(x):
    if isinstance(x, t.Tensor):
        return "x".join(str(k) for k in x.shape)
    if isinstance(x, (tuple, list)):
        return " | ".join(shape(v) for v in x)
    return type(x).__name__


def profile(tag):
    t.manual_seed(119)
    model = make(tag).eval()
    trace = []
    handles = []
    counter = Counter()

    def trace_module(key):
        def remember(module, args, out):
            counter[key] += 1
            trace.append(
                dict(
                    model=tag,
                    sequence=len(trace) + 1,
                    module=key,
                    call=counter[key],
                    kind=type(module).__name__,
                    tensors_in=shape(args),
                    tensors_out=shape(out),
                    own_parameters=sum(
                        v.numel() for v in module.parameters(recurse=False)
                    ),
                )
            )

        return remember

    for k, item in model.named_modules():
        if k and (
            isinstance(
                item,
                (
                    t.nn.Linear,
                    t.nn.Embedding,
                    t.nn.LSTM,
                    t.nn.Conv1d,
                    t.nn.LayerNorm,
                    t.nn.MultiheadAttention,
                ),
            )
            or "." not in k
        ):
            handles.append(item.register_forward_hook(trace_module(k)))
    args = example(819)
    with (
        t.no_grad(),
        sdpa_kernel(SDPBackend.MATH),
        FlopCounterMode(display=False) as mode,
    ):
        p, _, _ = apply(model, tag, args)
    assert p.shape == (1, 150, 7) and t.isfinite(p).all()
    for h in handles:
        h.remove()
    with t.no_grad():
        t.testing.assert_close(apply(model, tag, args)[0], p)
    counts = {str(k): v for k, v in mode.get_flop_counts()["Global"].items()}
    return (
        dict(
            model=tag,
            tracked_flop=mode.get_total_flops(),
            allocated=sum(v.numel() for v in model.parameters()),
        ),
        counts,
        trace,
    )


def run():
    t.set_num_threads(1)
    t.backends.mkldnn.enabled = False
    t.backends.mha.set_fastpath_enabled(False)
    frames = []
    rows = []
    operations = {}
    all_layers = []
    for name in TAGS:
        detail = static(name)
        info, ops, layers = profile(name)
        counts = detail[
            ["stored", "mean_nonzero", "loss_nonzero", "union_nonzero"]
        ].sum()
        assert counts.stored == info["allocated"]
        assert sum(ops.values()) == info["tracked_flop"] > 0
        print(name, counts.to_list(), info["tracked_flop"], ops, flush=True)
        rows.append(dict(**info, **counts.to_dict()))
        frames.append(detail)
        operations[name] = ops
        if name in DETAIL:
            all_layers.extend(layers)
    total = pd.DataFrame(rows)
    raw = pd.concat(frames, ignore_index=True)
    modules = raw.groupby(["model", "group"], as_index=False, sort=False).sum(
        numeric_only=True
    )
    top = total.set_index("model")
    assert top.loc["111", "stored"] == 471883
    assert top.loc["attention", "stored"] == 472317
    assert top.loc["111", "loss_nonzero"] < top.loc["111", "stored"]
    assert (top.loc[list(FACTORIAL), "stored"] == 471883).all()
    table(HERE / "network_profiles.csv", total)
    table(HERE / "network_components.csv", modules)
    table(HERE / "network_trace.csv", pd.DataFrame(all_layers))
    dump(
        HERE / "network_audit.json",
        dict(
            torch=str(t.__version__),
            device="cpu",
            threads=1,
            core=digest(WORK / "core/wet_field.py"),
            program=digest(HERE / "architecture.py"),
            probe_seeds=[3407, 4026],
            gradient="Nonzero at either of two random initializations and batches. Artificial labels and inputs. Column scale head perturbed away from its constant initialization.",
            magnitude="Any nonzero float32 element. These measurements give lower bounds for these computational pathways, not a count of identifiable parameters.",
            input="1 issue, 182 reference stations, 150 queries, 7 outputs. 168 h for adapters, 337 h supplied to all other functions. The base and temporal wrappers discard the first bin.",
            count="Supported dense products of PyTorch FlopCounterMode, counting two per multiply-add. CPU eager execution, non-fused LSTM and attention. Excludes sorting, indexing, elementwise activations, exponentials, normalization and IO. Includes all executed streamed branches, even outputs later suppressed.",
            ops=operations,
        ),
    )


if __name__ == "__main__":
    run()
