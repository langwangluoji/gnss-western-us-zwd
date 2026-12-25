"""Additional draws of the original initialization and training factors.

Usage in the project root: replicate_train.py check, then train --slot 0 / 1.
All optimizer, evaluation and CUDA graph calls use the archived trainer.
"""

import argparse
import hashlib
from time import monotonic
import torch as t
import numpy as np

from domain import HERE, ROOT, STORE, WORK, read, dump, digest
from replicate import (
    LOSS,
    ARCH,
    INITIAL,
    LOCK,
    PLAN,
    ORDER,
    experiments,
    group,
)

STEPS = 26000


def fingerprint(model):
    stamp = hashlib.sha256()
    for name, item in sorted(model.state_dict().items()):
        val = item.detach().cpu().contiguous().numpy()
        stamp.update(repr((name, str(val.dtype), val.shape)).encode("utf8"))
        stamp.update(val.tobytes())
    return stamp.hexdigest()


def point(pred, transport, target, q, arm):
    valid = t.isfinite(target)
    e = (pred - target.nan_to_num()) * valid
    return e.square().sum() / valid.sum().clamp_min(1)


def null_aux(module, x, result):
    # Zero only the auxiliary training contribution. Mean pathways remain.
    module.penalty = module.penalty * 0.0


def switches(tag):
    if tag not in ARCH and tag not in LOSS:
        raise KeyError(tag)
    return LOSS.get(tag, (1, 1, 1))


def initialized(tag, seed, graph, attention):
    t.manual_seed(seed)
    model = attention() if tag == "attention" else graph("111" if tag in LOSS else tag)
    if not switches(tag)[2]:
        model.register_forward_hook(null_aux)
    return model


def objectives(tag, normal, composite):
    increment, gaussian, _ = switches(tag)

    def disabled(*args):
        return 0.0 * composite(*args)

    return normal if increment else point, composite if gaussian else disabled


def lock_record(provenance, graph, attention):
    files = provenance()
    for name in (
        "replicate_plan.json",
        "replicate.py",
        "replicate_train.py",
        "attention_model.py",
        "inductive.py",
        "portable.py",
        "predict.py",
    ):
        path = HERE / name
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    files["export_sha256"] = digest(WORK / "core/wet_field.py")
    # No initialization or trajectory from any other region is used.
    states = {}
    for key in INITIAL:
        base = fingerprint(initialized("111", key, graph, attention))
        other = fingerprint(initialized("attention", key, graph, attention))
        for tag in (*ARCH, *LOSS):
            chk = fingerprint(initialized(tag, key, graph, attention))
            assert chk == (other if tag == "attention" else base)
        states[str(key)] = {"graph": base, "attention": other}
    assert len(set(a[k] for a in states.values() for k in a)) == 2 * len(INITIAL)
    return dict(
        seeds=INITIAL,
        order=ORDER,
        steps=STEPS,
        initial=states,
        archive=digest(PLAN),
        inputs=files,
        torch=str(t.__version__),
        device=t.cuda.get_device_name(),
    )


def check(ex, attention):
    from inductive import net

    tr = ex.tr
    args, y = ex.j.obs.batch(*(a[0] for a in tr.schedule(17, 4)))
    assert not args[-1].isfinite().any()
    x, g, q, active, h, _ = args
    init = 17
    graph = initialized("111", init, ex.Experiment, attention).cuda()
    with t.no_grad():
        ref, _, _ = graph(*args)
        aux = graph.penalty
    assert float(aux) > 0
    report = {}
    for tag in (*ARCH, *LOSS):
        obj, comp = objectives(tag, tr.objective, tr.composite)
        model = initialized(tag, init, ex.Experiment, attention).cuda()
        portable = initialized(tag, init, net.Experiment, net.AttentionField).cuda()
        assert fingerprint(model) == fingerprint(portable)
        p, a, v = model(*args)
        with t.no_grad():
            fresh = portable(*args)[0]
            t.testing.assert_close(fresh, p, rtol=1e-5, atol=1e-5)
            alt = model(
                x.masked_fill(~active[..., None], 677.0),
                g,
                q,
                active,
                h,
                t.randn_like(args[-1]),
            )[0]
            t.testing.assert_close(alt, p, rtol=1e-5, atol=1e-5)
        p, a, v = model(*args)
        if tag in LOSS:
            t.testing.assert_close(p, ref, atol=0, rtol=0)

        def empirical(fn):
            return (
                sum(
                    fn(p[i : i + 1], a[i : i + 1], y[i : i + 1], q[i : i + 1], tag)
                    for i in (0, 1)
                )
                * 0.5
            )

        main = empirical(obj)
        normal = empirical(tr.objective)
        single = empirical(point)
        joint = tr.composite(p, v, y, q)
        loss = main + 0.035 * comp(p, v, y, q) + 0.35 * model.penalty
        i, c, r = switches(tag)
        if tag in LOSS or tag == "111":
            t.testing.assert_close(model.penalty, r * aux, atol=0, rtol=0)
            expected = (
                single + i * (normal - single) + 0.035 * c * joint + 0.35 * r * aux
            )
            t.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)
        loss.backward()
        assert all(
            t.isfinite(z.grad).all() for z in model.parameters() if z.grad is not None
        )
        assert any(
            z.grad is not None and z.grad.abs().max() > 0 for z in model.parameters()
        )
        report[tag] = [
            float(el.detach())
            for el in (loss, main, normal, single, joint, model.penalty)
        ]
        print("objective", tag, report[tag], flush=True)
        del model, portable
    return report


def train(slot, ex, attention):
    from inductive import net  # ensure the portable source archive is present

    tr = ex.tr
    original, composite = tr.objective, tr.composite
    meta = lock_record(ex.provenance, ex.Experiment, attention)
    assert LOCK.is_file() and read(LOCK)["initial"] == meta["initial"]
    dump(LOCK, meta)
    schedule = ORDER[slot]
    plan = tr.schedule(schedule, STEPS)
    for tag, init, sampler in experiments(slot):
        assert sampler == schedule
        folder = group(tag, init, sampler)
        tr.out = folder.parent
        tr.out.mkdir(parents=True, exist_ok=True)
        expected = meta["initial"][str(init)][
            "attention" if tag == "attention" else "graph"
        ]
        identity = dict(
            init=init,
            sampler=sampler,
            arm=tag,
            initial=expected,
            steps=STEPS,
            lock=digest(LOCK),
            switches=list(switches(tag)),
        )
        label = folder / "receipt.json"
        if label.is_file():
            prev = read(label)
            assert all(prev[k] == v for k, v in identity.items())
            assert prev["weights"] == digest(folder / "final.pt")
            continue

        def build(arm, tag0=tag, init0=init, sha0=expected):
            assert arm == tag0
            model = initialized(arm, init0, ex.Experiment, attention)
            assert fingerprint(model) == sha0
            return model

        tr.Memory = build
        tr.objective, tr.composite = objectives(tag, original, composite)
        print("member", init, sampler, tag, flush=True)
        start = monotonic()
        if not (folder / "done").exists():
            tr.train(sampler, tag, plan)
        state = t.load(folder / "final.pt", map_location="cpu", weights_only=True)
        portable = initialized(tag, init, net.Experiment, net.AttentionField)
        portable.load_state_dict(state, strict=True)
        assert all(t.isfinite(x).all() for x in state.values())
        with np.load(folder / "errors.npz") as pkt:
            assert np.isfinite(pkt["errors"]).any()
        record = read_log(folder / "log.jsonl")
        assert record[-1]["step"] == STEPS
        dump(
            label,
            dict(
                identity,
                seconds=monotonic() - start,
                weights=digest(folder / "final.pt"),
                dev=digest(folder / "errors.npz"),
                curve=digest(folder / "log.jsonl"),
            ),
        )
        print("complete", tag, init, sampler, digest(label), flush=True)
        del state, portable
        t.cuda.empty_cache()


def read_log(path):
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["check", "train"])
    p.add_argument("--slot", type=int, choices=[0, 1])
    opt = p.parse_args()
    if (HERE / "evaluation_seal.json").exists() or (STORE / "verification").exists():
        raise RuntimeError("Completed blind predictions cannot be updated.")
    import experiment as ex
    from attention_model import AttentionField

    assert ex.N == STEPS and tuple(ex.SEEDS) == ORDER
    if opt.stage == "check":
        checks = check(ex, AttentionField)
        rec = lock_record(ex.provenance, ex.Experiment, AttentionField)
        dump(LOCK, rec)
        dump(
            HERE / "replicate_check.json",
            dict(
                initial=rec["initial"],
                lock=digest(LOCK),
                objectives=checks,
                order=[
                    "total",
                    "actual_point_objective",
                    "with_differences",
                    "point_only",
                    "unweighted_composite",
                    "half_reference",
                ],
            ),
        )
    else:
        assert opt.slot is not None
        train(opt.slot, ex, AttentionField)


if __name__ == "__main__":
    main()
