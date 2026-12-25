"""Frozen-network diagnostics using only references, time and query geometry."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch as t

from domain import HERE, STORE, WORK, read, digest, dump, inputs
from inductive import net
from predict import load, SEEDS, PRED
from removal import PATH

DEST = STORE / "probes"
TIME_BANDS = ((0, 1), (1, 7), (7, 24), (24, 72), (72, 168), (168, 337))
SPACE_BANDS = (0, 25, 50, 100, 150, 300, 600, 1000, 5000)
HEIGHT_BANDS = (0, 100, 250, 500, 1000, 5000)
LAYER_LABELS = (
    "abs_total",
    "signed",
    "d50",
    "d90",
    "lag50",
    "lag90",
    "near",
    "within100",
    "age0",
    "age1_6",
    "age7_23",
    "age24_71",
    "age72_167",
    "age168_336",
)
READ_LABELS = (
    "d50",
    "d90",
    "mean_km",
    "n_eff",
    "within100",
    "nearest",
    "H_km",
    "speed",
    "shift_x",
    "shift_y",
    "att_x",
    "att_y",
    "correction",
    "carry",
    "nonlinear",
    "local",
    "gain",
    "var_reduction",
    "delta",
    "gate",
)
REF_LABELS = (
    "source_h",
    "recent_present",
    "history_fraction",
    "height_km",
    "cap24",
    "cap72",
    "cap168",
    "cap336",
    "patch7_23",
    "patch24_71",
    "patch72_167",
    "patch168_335",
    "patch_mean_bin_age",
)


def batches(sample, ix, selected, batch):
    z = t.as_tensor(sample["z"], device="cuda", dtype=t.float32)
    g = t.as_tensor(sample["g"], device="cuda", dtype=t.float32)
    q = t.as_tensor(sample["q"], device="cuda", dtype=t.float32)
    coords = np.asarray(ix) if selected is None else np.repeat(ix, selected.shape[1])
    hours = t.as_tensor(sample["ts"][coords], device="cuda", dtype=t.long)
    if selected is not None:
        row = t.as_tensor(selected.ravel(), device="cuda", dtype=t.long)
    offsets = t.arange(-336, 1, device="cuda") - int(sample["start"])
    for first in range(0, len(hours), batch):
        span = slice(first, first + batch)
        h = hours[span]
        x = z[h[:, None] + offsets].transpose(1, 2).contiguous()
        geo = g.expand(len(h), -1, -1)
        query = q.expand(len(h), -1, -1) if selected is None else q[row[span], None]
        mask = t.ones(geo.shape[:2], device="cuda", dtype=t.bool)
        yield x, geo, query, mask, h


def percentiles(values, mass):
    cum = mass.cumsum(-1)
    out = []
    for p in (0.5, 0.9):
        at = (cum < p).sum(-1, keepdim=True).clamp_max(cum.size(-1) - 1)
        out.append(values.expand_as(mass).gather(-1, at).squeeze(-1))
    return out


class Trace:
    """Capture the final issue pass. Hooks see the actual normalized read weights."""

    def __init__(self, model):
        self.model = model
        self.handles = []

    def __enter__(self):
        self.orig_norm = net.normalize
        self.orig_links = net.links

        def remember(logit, valid):
            w = self.orig_norm(logit, valid)
            if w.ndim == 5 and w.shape[-3:] == (7, 8, 64):
                self.mass = w
            return w

        def track(g, q, active, k, exclude=False):
            result = self.orig_links(g, q, active, k, exclude)
            if k == 64:
                self.idx, self.edge, self.valid, self.xy = result
            return result

        def height(module, args, output):
            self.H = 1 + 3 * output.sigmoid()

        def update(module, args, output):
            self.u = args[0]
            self.y = output

        net.normalize = remember
        net.links = track
        self.handles = [
            self.model.height.register_forward_hook(height),
            self.model.update.register_forward_hook(update),
        ]
        return self

    def __exit__(self, *args):
        net.normalize = self.orig_norm
        net.links = self.orig_links
        for hook in self.handles:
            hook.remove()

    def summary(self, x, g):
        prob = self.mass.mean(-2)
        t.testing.assert_close(
            prob.sum(-1), t.ones_like(prob[..., 0]), atol=2e-5, rtol=2e-5
        )
        distance = self.xy.norm(dim=-1)[:, :, None]
        attention = prob @ self.xy
        d50, d90 = percentiles(distance, prob)
        speedraw = self.model.flow_raw
        velocity = 65 * speedraw / (1 + speedraw.square().sum(-1, keepdim=True)).sqrt()
        shift = -velocity[:, :, None, :] * self.model.leads[None, None, :, None]
        speed = velocity.norm(dim=-1)[..., None].expand_as(d50)
        scale = net.gather(self.H, self.idx).squeeze(-1)[:, :, None]
        delta = self.u[..., 0] * 45
        gate = 0.35 * self.y[..., 0].sigmoid()
        carry = gate * delta
        nonlinear = 9 * self.y[..., 1].tanh()
        summary = t.stack(
            [
                d50,
                d90,
                (distance * prob).sum(-1),
                1 / prob.square().sum(-1),
                (prob * (distance <= 100)).sum(-1),
                prob[..., 0],
                (prob * scale).sum(-1),
                speed,
                shift[..., 0],
                shift[..., 1],
                attention[..., 0],
                attention[..., 1],
                carry + nonlinear,
                carry,
                nonlinear,
                self.u[..., 2] * 45,
                self.u[..., 3] * 45,
                self.u[..., 4],
                delta,
                gate,
            ],
            -1,
        )
        bank = self.model.long
        patch_mass = bank.mass.reshape(len(x), -1, 35)[:, : x.shape[1]]
        t.testing.assert_close(
            patch_mass.sum(-1), bank.weights.sum(-1), atol=2e-5, rtol=2e-5
        )
        soft = t.stack(
            [
                patch_mass[:, :, i:j].sum(-1)
                for i, j in [(0, 12), (12, 20), (20, 28), (28, 35)]
            ],
            -1,
        )
        center = (patch_mass * bank.ends).sum(-1)
        refs = t.cat(
            [
                3000 * g[..., 2:3],
                x[..., -1:].isfinite().float(),
                x[..., -336:].isfinite().float().mean(-1, keepdim=True),
                self.H,
                bank.weights,
                soft,
                center[..., None],
            ],
            -1,
        )
        assert refs.size(-1) == len(REF_LABELS) and summary.size(-1) == len(READ_LABELS)
        return summary, refs, prob


@t.no_grad()
def signal(model, sample, ix):
    readings = []
    signatures = []
    outputs = []
    errors = []
    with Trace(model) as signal_state:
        for args in batches(sample, ix, None, 4):
            p = model(*args)[0] * 45 + 80
            raw, sources, prob = signal_state.summary(args[0], args[1])
            readings.append(raw.cpu().numpy())
            signatures.append(sources.cpu().numpy())
            outputs.append(p.cpu().numpy())
            errors.append(float(model.inverse_error))
    with t.no_grad():
        check = next(batches(sample, ix, None, 4))
        control = model(*check)[0] * 45 + 80
        np.testing.assert_allclose(
            outputs[0], control.cpu().numpy(), atol=2.0e-4, rtol=1.0e-5
        )
    return (
        np.concatenate(readings),
        np.concatenate(signatures),
        np.concatenate(outputs),
        max(errors),
    )


def sensitivity(x, grad, g, q):
    assert t.isfinite(grad).all()
    invalid = grad.masked_select(~x.isfinite())
    if invalid.numel():
        assert not invalid.count_nonzero()
    total = grad.abs().sum((1, 2))
    assert total.min() > 0.0
    w = grad.abs() / total[:, None, None]
    spatial = w.sum(2)
    temporal = w.sum(1).flip(-1)
    distance = (g[:, :, :2] - q[:, :, :2]).norm(dim=-1) * 1000
    gap = (g[:, :, 2] - q[:, :, 2]).abs() * 3000
    d, index = distance.sort(1)
    mass = spatial.gather(1, index)
    d50, d90 = percentiles(d, mass)
    a50, a90 = percentiles(t.arange(x.shape[2], device=x.device)[None], temporal)
    stats = t.stack(
        [
            total,
            grad.sum((1, 2)),
            d50,
            d90,
            a50.float(),
            a90.float(),
            mass[:, 0],
            (spatial * (distance <= 100)).sum(-1),
            *[temporal[:, i:j].sum(1) for i, j in TIME_BANDS],
        ],
        -1,
    )

    def bands(v, b):
        return t.stack(
            [
                (spatial * ((v > lo) & (v <= hi))).sum(1)
                if lo
                else (spatial * (v <= hi)).sum(1)
                for lo, hi in zip(b, b[1:])
            ],
            -1,
        )

    return stats, bands(distance, SPACE_BANDS), bands(gap, HEIGHT_BANDS)


def gradients(model, sample, ix, chosen):
    # One query per item. LSTM training mode only enables a cuDNN tape.
    # Single layer with zero dropout, and no running statistics.
    assert model.cell.dropout == 0
    model.requires_grad_(False)
    model.cell.train()
    start = monotonic()
    outputs = []
    summary = []
    horizontal = []
    vertical = []
    validation = []
    for j, args in enumerate(batches(sample, ix, chosen, 6)):
        x, g, q, active, h = args
        x.requires_grad_(True)
        y = 45 * model(x, g, q, active, h)[0][:, 0] + 80
        outputs.append(y.detach().cpu().numpy())
        stats = []
        test = []
        for number, k in enumerate((0, 6)):
            grad = t.autograd.grad(y[:, k].sum(), x, retain_graph=number == 0)[0]
            stats.append(sensitivity(x, grad, g, q))
            if j < 3:
                test.append(grad)
        main, space, height = [
            t.stack(v, 1).detach().cpu().numpy() for v in zip(*stats)
        ]
        summary.append(main)
        horizontal.append(space)
        vertical.append(height)
        if j < 3:
            with t.no_grad():
                direction = t.as_tensor(
                    np.random.default_rng(7981 + j).choice([-1.0, 1.0], x.shape),
                    dtype=x.dtype,
                    device=x.device,
                )
                direction = direction * x.isfinite()
                eps = 0.025
                forward = [
                    model(x + s * eps * direction, g, q, active, h)[0][:, 0, [0, 6]]
                    * 45
                    + 80
                    for s in (-1, 1)
                ]
                fd = (forward[1] - forward[0]) / (2 * eps)
                ad = t.stack([(grad * direction).sum((1, 2)) for grad in test], 1)
                validation.append(t.stack([ad, fd], -1).cpu().numpy())
        if j % 100 == 99:
            print("Jacobian", 6 * (j + 1), round(monotonic() - start, 1), flush=True)
    model.cell.eval()
    return tuple(
        np.concatenate(v) for v in (summary, horizontal, vertical, outputs, validation)
    )


def run(check):
    assert not (STORE / "verification").exists()
    sample = inputs()
    assert digest(PATH) == read(PATH.with_suffix(".json"))["data"]
    ix = np.load(PATH)["ix"]
    gen = np.random.default_rng(19510)
    # Shuffle within consecutive 25-origin sets while keeping every issue unique.
    n = len(sample["q"])
    chosen = []
    remaining = []
    for _ in ix:
        if len(remaining) < 12:
            fresh = gen.permutation(n).tolist()
            old = set(remaining)
            remaining.extend(
                [k for k in fresh if k not in old] + [k for k in fresh if k in old]
            )
        chosen.append(remaining[:12])
        remaining = remaining[12:]
    chosen = np.array(chosen)
    assert np.all(np.diff(np.sort(chosen, axis=1), axis=1) > 0)
    if check:
        ix, chosen = ix[:3], chosen[:3]
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.set_float32_matmul_precision("highest")
    DEST.mkdir(exist_ok=True, parents=True)
    note = {}
    for seed in SEEDS:
        model, weight = load("continued", seed)
        readout, refs, p, inverse = signal(model, sample, ix)
        main, space, height, sub, compare = gradients(model, sample, ix, chosen)
        subfull = p[np.arange(len(ix))[:, None], chosen].reshape(-1, 7)
        deviation = np.max(np.abs(sub - subfull))
        num = np.abs(compare[..., 0] - compare[..., 1])
        print(
            "audit",
            seed,
            inverse,
            deviation,
            np.quantile(num, [0.50, 0.95, 1]),
            np.mean(main, 0).round(3),
            flush=True,
        )
        assert deviation < 0.005 and inverse < 0.005
        assert np.quantile(num, 0.95) < 0.04 and num.max() < 0.15
        for arg in (space, height):
            np.testing.assert_allclose(arg.sum(-1), 1, atol=2e-5, rtol=1e-5)
        np.testing.assert_allclose(main[..., 8:].sum(-1), 1, atol=2e-5, rtol=1e-5)
        with np.load(PRED / f"continued_{seed}.npz") as f:
            old = np.quantile(np.abs(p - f["p"][ix]), [0.5, 0.95, 0.999, 1])
        if not check:
            file = DEST / f"diagnostic_{seed}.npz"
            data = dict(
                ix=ix,
                chosen=chosen,
                readout=readout,
                refs=refs,
                p=p,
                summary=main,
                space=space,
                height=height,
                compare=compare,
            )
            if not file.exists():
                np.savez(file, **data)
            with np.load(file) as f:
                for k, v in data.items():
                    np.testing.assert_array_equal(f[k], v)
            note[str(seed)] = dict(
                data=digest(file),
                weights=weight,
                inverse_error_max=float(inverse),
                single_query_max_mm=float(deviation),
                frozen_mm=old.tolist(),
                derivative_differences=np.quantile(num, [0.5, 0.95, 1.0]).tolist(),
                n_differentiated=len(sub),
                n_checked=int(num.size),
            )
        del model
        t.cuda.empty_cache()
    if not check:
        dump(
            HERE / "probe_audit.json",
            dict(
                results=note,
                origins=len(ix),
                reference_variables=REF_LABELS,
                query_variables=READ_LABELS,
                sensitivity_variables=LAYER_LABELS,
                plan=digest(HERE / "representation_plan.json"),
                program=digest(Path(__file__)),
                core=digest(WORK / "core/wet_field.py"),
                packed=read(HERE / "reference_snapshot.json")["packed"],
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
