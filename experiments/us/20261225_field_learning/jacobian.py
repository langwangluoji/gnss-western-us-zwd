"""Split the current-pass spatial read into seven paths without retraining.

Use a CPU process with PyTorch. Writes only case-level diagnostics to STORE and
publishes aggregates with separate numerical error checks. No query series.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch as t

from domain import HERE, STORE, WORK, digest, dump, read, inputs, table
from jacobian_common import (
    PATHS,
    AGGREGATES,
    METRICS,
    score_differential,
    decompose,
    response,
    check_summary,
)
from predict import load, SEEDS
from probes import Trace, DEST, net
from resampling import FACTORIAL

OUT = STORE / "jacobians"
DESIGN = HERE / "jacobian_plan.json"
LEADS = (0, 6)


class Recorder(Trace):
    """Retain the last pass through each module."""

    def __enter__(self):
        super().__enter__()

        def save(key):
            def hook(module, args, out):
                setattr(self, key, out)

            return hook

        for key, module in (
            ("route", self.model.route),
            ("node", self.model.node_k),
            ("relative", self.model.edge_k),
            ("residual", self.model.head.mean),
            ("extra", self.model.fuse),
        ):
            self.handles.append(module.register_forward_hook(save(key)))

        # Keep the operational clock evaluations fixed for the precision check.
        def precision(module, args):
            return (args[0].to(module.weight.dtype),)

        self.handles.append(self.model.time.register_forward_pre_hook(precision))
        return self

    def branches(self, x, g, y, level):
        assert self.idx.shape == (len(x), 1, 64)
        raw = x[..., -168:]
        age = raw.isfinite().flip(-1).float().argmax(-1)
        recent = raw.flip(-1).gather(2, age[..., None]).squeeze(-1)
        last = net.gather(recent.nan_to_num(), self.idx)
        H = net.gather(self.H, self.idx).squeeze(-1)
        scale = ((self.edge[..., 2] / H).clamp(-1, 1)).exp()
        lifted = last * scale
        w = self.mass
        t.testing.assert_close(w.sum(-1), t.ones_like(w[..., 0]), rtol=2e-6, atol=2e-6)
        layer = (w * lifted[:, :, None, None]).sum(-1).mean(-1)
        t.testing.assert_close(layer, 45 * level + 80, rtol=2e-6, atol=5e-5)
        residual = 45.0 * self.residual[..., 0] + 9.0 * self.extra[..., 1]
        update = (
            15.75 * self.y[..., 0].sigmoid() * self.u[..., 0]
            + 9.0 * self.y[..., 1].tanh()
        )
        t.testing.assert_close(layer + residual + update, y, rtol=3e-6, atol=7e-5)
        tail = (len(x), 1, 64, 8, 8)
        r = self.route.reshape(len(x), 1, 7, 8, 8)
        edge = self.relative.reshape(tail).permute(0, 1, 3, 2, 4)
        node = net.gather(self.node, self.idx).reshape(tail).permute(0, 1, 3, 2, 4)
        assert not edge.requires_grad
        query_term = t.einsum("bnthd,bnhkd->bnthk", r, (edge + node).detach()) / 8**0.5
        node_term = t.einsum("bnthd,bnhkd->bnthk", r.detach(), node) / 8**0.5
        f = self.model.flow_raw
        v = 65 * f / (1 + f.square().sum(-1, keepdim=True)).sqrt()
        centre = -v[:, :, None, :] * self.model.leads[None, None, :, None]
        d2 = (self.xy[:, :, None] - centre[:, :, :, None]).square().sum(-1)
        movement = -1.7 * t.log1p(
            d2[:, :, :, None] / self.model.radii[:, None].square()
        )
        stale = net.gather(age, self.idx).float().log1p()
        prob = self.orig_norm(
            query_term + movement - 0.8 * stale[:, :, None, None],
            self.valid[:, :, None, None],
        )
        t.testing.assert_close(prob, w, rtol=1.0e-5, atol=3e-6)
        c = score_differential(w, lifted[:, :, None])
        return dict(
            direct=(w.detach().mean(-2) * (last * scale.detach())[:, :, None]).sum(-1),
            height=(w.detach().mean(-2) * (last.detach() * scale)[:, :, None]).sum(-1),
            query=(c * query_term).sum((-1, -2)),
            key=(c * node_term).sum((-1, -2)),
            shift=(c * movement).sum((-1, -2)),
            decoder=residual,
            update=update,
        )


def group(tag, args, model, verify=False):
    x, g, q, valid, h = args
    source = x.detach().clone().requires_grad_(True)
    with Recorder(model) as t0:
        scaled, level, _ = model(source, g, q, valid, h)
        y = 45 * scaled + 80
        parts = t0.branches(source, g, y, level)
    distances = (g[..., :2] - q[..., :2]).norm(dim=-1) * 1000
    rows, derivatives, mismatch = [], [], []
    for lead in LEADS:
        pieces = {k: v[:, 0, lead] for k, v in parts.items()}
        jac, err = decompose(y[:, 0, lead], source, pieces)
        assert jac.isfinite().all()
        assert jac.masked_select(~x[:, None].isfinite()).count_nonzero() == 0
        assert lead or jac[:, 4].count_nonzero() == 0
        if tag[1] == "0":
            assert jac[:, 2:4].count_nonzero() == 0
        if tag[2] == "0":
            assert jac[:, 1].count_nonzero() == 0
        rows.append(response(jac, distances))
        if verify:
            derivatives.append(jac)
        mismatch.append(err)
    out = np.stack(rows, 1)
    return out, max(mismatch), check_summary(out), derivatives


def sample_order():
    probe = read(HERE / "probe_audit.json")
    results = []
    for seed in SEEDS:
        p = DEST / f"diagnostic_{seed}.npz"
        assert digest(p) == probe["results"][str(seed)]["data"]
        with np.load(p) as f:
            results.append(
                np.stack([np.repeat(f["ix"], 12), f["chosen"].ravel()], axis=1)
            )
    np.testing.assert_array_equal(*results)
    assert results[0].shape == (1608, 2)
    return results[0]


def batch(sample, rows, dtype=t.float32):
    ix, iq = rows.T
    hours = sample["ts"][ix]
    ts = hours - sample["start"]
    assert ts.min() >= 336
    x = sample["z"][ts[:, None] + np.arange(-336, 1)].transpose(0, 2, 1).copy()
    x = t.as_tensor(x, dtype=dtype)
    g = t.as_tensor(sample["g"], dtype=dtype).expand(len(x), -1, -1)
    q = t.as_tensor(sample["q"][iq, None], dtype=dtype)
    return x, g, q, t.ones(g.shape[:2], dtype=t.bool), t.as_tensor(hours, dtype=t.long)


def precision(tag, seed, sample, rows, model):
    # Same observation table, two precision paths. The CPU LSTM in float64 uses
    # a different linear algebra kernel. A finite difference uses no hooks.
    fine = load(tag, seed, "cpu")[0].double().requires_grad_(False)
    a = batch(sample, rows)
    b = batch(sample, rows, t.float64)
    f = group(tag, a, model, True)
    d = group(tag, b, fine, True)
    assert f[1] < 1e-4 and d[1] < 1e-9
    g32 = t.stack(f[-1], 1).double()
    g64 = t.stack(d[-1], 1)
    gap = (g32 - g64).abs().max().item()
    # Central finite differences at retained observations. The context
    # contains no derivative hooks in this check.
    rng = np.random.default_rng(1210 + seed)
    x = a[0]
    diffs = []
    for i in range(3):
        direction = (
            t.as_tensor(rng.choice([-1.0, 1.0], x.shape), dtype=x.dtype) * x.isfinite()
        )
        eps = 0.025
        p = [
            model(x + sign * eps * direction, *a[1:])[0][:, 0, list(LEADS)]
            for sign in (-1, 1)
        ]
        measured = (p[1] - p[0]) * 45 / (2 * eps)
        exact = (g32[:, :, -1] * direction[:, None]).sum((-1, -2))
        diffs.append((measured - exact).abs().max().item())
    w = dict(
        fp32_sum_error=f[1],
        fp64_sum_error=d[1],
        difference=gap,
        direction_error=max(diffs),
        n=len(rows),
    )
    print("precision", tag, seed, w, flush=True)
    assert max(diffs) < 0.06 and gap < 0.005
    return w


def infer(tag, seed, sample, order, check=False):
    st = monotonic()
    model, weights = load(tag, seed, "cpu")
    model.requires_grad_(False)
    path = OUT / f"{tag}_{seed}.npz"
    mark = path.with_suffix(".json")
    base = dict(
        model=tag,
        seed=seed,
        train=weights,
        raw=digest(STORE / "references.npz"),
        core=digest(WORK / "core/wet_field.py"),
        design=digest(DESIGN),
        code=digest(Path(__file__)),
        algebra=digest(HERE / "jacobian_common.py"),
        probes=digest(HERE / "probes.py"),
        prediction=digest(HERE / "predict.py"),
        version=str(t.__version__),
    )
    if mark.exists() and not check:
        old = read(mark)
        assert old["inputs"] == base and old["file"] == digest(path)
        return
    j = precision(tag, seed, sample, order[::397][:4], model)
    if check:
        return
    sections = []
    gerr, serr = 0.0, 0.0
    for i in range(0, len(order), 6):
        u, v, w, _ = group(tag, batch(sample, order[i : i + 6]), model)
        sections.append(u)
        gerr = max(gerr, v)
        serr = max(serr, w)
        if ((i + 6) % 180 == 0) or i + 6 == len(order):
            print(
                "gradients",
                tag,
                seed,
                i + 6,
                gerr,
                serr,
                round(monotonic() - st, 1),
                flush=True,
            )
    data = np.concatenate(sections)
    assert gerr < 1.0e-4 and serr < 1.0e-4
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez(path, order=order, values=data)
    with np.load(path) as d:
        np.testing.assert_array_equal(d["order"], order)
        np.testing.assert_array_equal(d["values"], data)
    dump(
        mark,
        dict(
            inputs=base,
            file=digest(path),
            check=j,
            max_derivative_error=gerr,
            max_projection_error=serr,
        ),
    )


def summarize():
    series, records = [], []
    order = sample_order()
    for tag in FACTORIAL:
        for seed in SEEDS:
            path = OUT / f"{tag}_{seed}.npz"
            mark = read(path.with_suffix(".json"))
            assert mark["file"] == digest(path)
            base = mark["inputs"]
            assert base["code"] == digest(Path(__file__))
            assert base["algebra"] == digest(HERE / "jacobian_common.py")
            assert base["design"] == digest(DESIGN)
            assert base["train"] == load(tag, seed, "cpu")[1]
            records.append(
                {
                    **base,
                    **mark["check"],
                    **{
                        k: mark[k]
                        for k in (
                            "file",
                            "max_derivative_error",
                            "max_projection_error",
                        )
                    },
                }
            )
            with np.load(path) as d:
                np.testing.assert_array_equal(d["order"], order)
                raw = d["values"]
            check_summary(raw)
            for j, lead in enumerate(LEADS):
                for ix, part in enumerate(PATHS + AGGREGATES):
                    a = raw[:, j, ix]
                    ok = np.isfinite(a[:, 5])
                    zero = [
                        "negative",
                        "d50",
                        "d90",
                        "within100",
                        "age0",
                        "age0_6",
                        "age168plus",
                        "cosine",
                    ]
                    series.append(
                        dict(
                            model=tag,
                            seed=seed,
                            lead=lead,
                            path=part,
                            cases=len(a),
                            nonzero=ok.sum(),
                            **{
                                k: (float(a[ok, i].mean()) if ok.any() else np.nan)
                                if k in zero
                                else float(a[:, i].mean())
                                for i, k in enumerate(METRICS)
                            },
                        )
                    )
    rows = pd.DataFrame(series)
    table(HERE / "jacobian_members.csv", rows)
    table(
        HERE / "jacobian_paths.csv",
        rows.drop(columns="seed")
        .groupby(["model", "lead", "path"], as_index=False)
        .mean(),
    )
    table(HERE / "jacobian_checks.csv", pd.DataFrame(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "run", "summary"])
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--models", nargs="+", choices=FACTORIAL, default=FACTORIAL)
    a = parser.parse_args()
    if a.mode == "summary":
        summarize()
    else:
        data = inputs()
        order = sample_order()
        for s in a.seeds:
            for model in a.models:
                infer(model, s, data, order, a.mode == "check")
