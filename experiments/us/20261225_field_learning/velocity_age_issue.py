"""Run the registered day-old direction and speed interventions on CPU."""

import argparse
from time import monotonic
import numpy as np
import torch as t
from domain import HERE, STORE, digest, dump, read
from predict import load
from velocity_age import (
    DELAY,
    CONTEXT,
    PANELS,
    SEEDS,
    SCENARIOS,
    case,
    archive,
    recipe,
    path,
    check,
    evidence,
    section,
    physical,
    interchange,
)


def cut(x, h, k):
    first, last, lag = section(k)
    assert x.shape[-1] == CONTEXT
    prefix = t.full_like(x[..., :DELAY], float("nan"))
    return t.cat((prefix, x[..., first:last]), -1), h - lag


def exchange(d, s):
    a = t.linalg.vector_norm(d, dim=-1, keepdim=True)
    b = t.linalg.vector_norm(s, dim=-1, keepdim=True)
    return t.where(a > 0, d * (b / t.where(a > 0, a, 1.0)), s)


def physical_torch(x):
    return 65 * x / (1 + x.square().sum(-1, keepdim=True)).sqrt()


def evaluate(model, x, g, q, a, h, replacement=None):
    calls = []

    def change(module, args, value):
        i = len(calls)
        assert i < 2
        target = value if replacement is None else replacement[..., i, :]
        assert target.shape == value.shape
        calls.append(target)
        return target

    # Replace actual outputs, before the network records its own diagnostic copy.
    action = model.velocity.register_forward_hook(change, prepend=True)
    try:
        p, _, _ = model(x, g, q, a, h)
    finally:
        action.remove()
    assert len(calls) == 2
    return p * 45 + 80, t.stack(calls, -2)


def forward(model, x, g, q, a, h, test=False):
    raw = {}
    for which in ("C", "D"):
        short, when = cut(x, h, which)
        if test:
            t.testing.assert_close(
                short[..., DELAY:],
                x[..., 24:] if which == "C" else x[..., :-24],
                equal_nan=True,
            )
            assert short[..., :DELAY].isnan().all()
            t.testing.assert_close(when, h if which == "C" else h - 24)
            extra = x.clone()
            if which == "C":
                extra[..., :24] = 901.0
            else:
                extra[..., -24:] = 901.0
            t.testing.assert_close(short, cut(extra, h, which)[0], equal_nan=True)
        _, raw[which] = evaluate(model, short, g, q, a, when)
    baseline, orig = evaluate(model, x, g, q, a, h)
    embeddings = (model.ref_hidden, model.node_update)

    def unchanged():
        for original, current in zip(embeddings, (model.ref_hidden, model.node_update)):
            t.testing.assert_close(original, current, rtol=0, atol=0)

    if test:
        direct = model(x, g, q, a, h)[0] * 45 + 80
        t.testing.assert_close(direct, baseline, rtol=0, atol=0)
        replay, _ = evaluate(model, x, g, q, a, h, orig)
        t.testing.assert_close(replay, baseline, rtol=0, atol=0)
        unchanged()
    out = {k: physical_torch(r) for k, r in raw.items()}
    out["F"] = baseline
    for code in SCENARIOS[1:]:
        d, s = code
        value = raw[d] if d == s else exchange(raw[d], raw[s])
        if test:
            v = physical_torch(value)
            np.testing.assert_allclose(
                v.numpy(),
                interchange(
                    physical(raw[d].double().numpy()), physical(raw[s].double().numpy())
                ),
                atol=2e-5,
                rtol=2e-6,
            )
            np.testing.assert_allclose(
                t.linalg.vector_norm(v, dim=-1),
                t.linalg.vector_norm(out[s], dim=-1),
                atol=2e-5,
                rtol=2e-6,
            )
        out[code], actual = evaluate(model, x, g, q, a, h, value)
        unchanged()
        t.testing.assert_close(value, actual, rtol=0, atol=0)
    return out, physical_torch(orig)


@t.inference_mode()
def process(model, seed, panel, data, info, test=False):
    tic = monotonic()
    dest = path(panel, seed)
    b = info["batch"]
    g = t.as_tensor(data["g"], dtype=t.float32).expand(b, -1, -1)
    q = t.as_tensor(data["q"], dtype=t.float32).expand(b, -1, -1)
    a = t.ones(g.shape[:2], dtype=t.bool)
    z = t.as_tensor(data["z"], dtype=t.float32)
    start = int(data["start"])
    ts = data["ts"]
    assert ts[0] >= start + 336 and ts[-1] < start + len(z)
    # Both registered issue inventories leave four real rows in the last batch.
    assert len(ts) % b == 4
    it = np.pad(ts, (0, -len(ts) % b), mode="edge").reshape(-1, b)
    if test:
        it = it[[0, len(it) // 2, -1]]
    flat = it.ravel() if test else ts
    results = {}
    for i, hour in enumerate(it):
        h = t.as_tensor(hour)
        x = z[h[:, None] - start + t.arange(-336, 1)].transpose(1, 2).contiguous()
        out, original = forward(model, x, g, q, a, h, test=test or i == 0)
        if panel == "balloon":
            out["original"] = original[..., 1, :]
        for tag, y in out.items():
            if i == 0:
                results[tag] = np.empty((it.size, *y.shape[1:]), dtype="f4")
            results[tag][i * b : (i + 1) * b] = y.numpy()
        if i % 80 == 0 or i == len(it) - 1:
            print(panel, seed, i + 1, len(it), round(monotonic() - tic, 1), flush=True)
    results = {key: y[: len(flat)] for key, y in results.items()}
    assert all(np.isfinite(y).all() for y in results.values())
    with np.load(archive(panel, seed)) as old:
        hit = np.searchsorted(ts, flat)
        np.testing.assert_array_equal(ts[hit], flat)
        if panel == "balloon":
            np.testing.assert_array_equal(old["ts"][hit] - 6, flat)
            np.testing.assert_array_equal(old["sites"], data["names"])
            np.testing.assert_allclose(
                results.pop("original"), old["v6"][hit], atol=1e-4, rtol=1e-5
            )
            err = results["F"][..., 6] - old["motion"][hit]
        else:
            err = results["F"] - old["p"][hit]
    values = np.quantile(abs(err), [0.5, 0.95, 0.999, 1]).tolist()
    counts = {
        k: int((np.linalg.norm(results[k], axis=-1) == 0).sum()) for k in ("C", "D")
    }
    diffs = {
        key: float(abs(results[key][..., 6] - results["CC"][..., 6]).mean())
        for key in SCENARIOS
    }
    print(panel, seed, counts, values, diffs, flush=True)
    assert values[2] < 0.2 and values[-1] < 1.0
    if test:
        return
    results.update(names=data["names"], ts=ts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        with dest.open("xb") as fout:
            np.savez(fout, **results)
    with np.load(dest) as saved:
        for k, y in results.items():
            np.testing.assert_array_equal(saved[k], y)
    dump(
        dest.with_suffix(".json"),
        dict(
            recipe=info,
            file=digest(dest),
            replay=values,
            zero=counts,
            abs_vs_CC=differences(diffs),
        ),
    )
    check(panel, seed, data)


def differences(values):
    assert values["CC"] == 0 and all(values[k] > 0 for k in ("CD", "DC", "DD"))
    return values


def issue(seed, test):
    t.set_num_threads(2)
    model, weights = load("continued", seed, "cpu")
    assert model.kind == "joint" and model.mode == "blind" and model.flow
    for panel in PANELS:
        info = recipe(panel, seed)
        assert weights == info["weights"]
        data = case(panel)
        record = path(panel, seed).with_suffix(".json")
        if record.is_file() and not test:
            assert read(record) == check(panel, seed, data)
            continue
        process(model, seed, panel, data, info, test)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, choices=SEEDS)
    args.add_argument("--test", action="store_true")
    opt = args.parse_args()
    assert (
        __debug__
        and not (STORE / "verification").exists()
        and not (HERE / "evaluation_seal.json").exists()
    )
    if opt.seed:
        issue(opt.seed, opt.test)
    else:
        assert not opt.test
        print(evidence(writing=True))
