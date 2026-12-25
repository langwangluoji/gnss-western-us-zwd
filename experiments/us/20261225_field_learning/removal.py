"""Counterfactual masking of measured sources. Reads no target observations."""

import argparse
from time import monotonic
import numpy as np

from domain import HERE, WORK, STORE, inputs, digest, read, dump, utc
from geostatistics import spatial_inputs, FILE as BASELINES

ROOT = STORE / "removal"
PATH = ROOT / "plan.npz"
TAGS = ("unchanged", "nearest4", "middle4", "farthest4")


def pick(times):
    b = (times - utc("2025-01-01")) // (24 * 5)
    gen = np.random.default_rng(91225)
    return np.array([gen.choice(np.flatnonzero(b == v)) for v in np.unique(b)])


def design(sample):
    g, q, ts, z, start = [sample[k] for k in ("g", "q", "ts", "z", "start")]
    g, q = g.astype(float), q.astype(float)
    cov, distance, _, lift = spatial_inputs(g, q)
    ix = pick(ts)
    hours = ts[ix] - int(start)
    obs = z[hours].astype(float)
    assert np.isfinite(obs).sum(-1).min() >= 32
    # Fix the same initial order as the archived local kriging estimator.
    # GOL2 and GOLD have equal projected coordinates in float32. Subsetting
    # after ranking prevents unrelated removals from changing tied ranks.
    rank = np.full((len(obs), len(q), len(g)), -1, dtype=np.int64)
    for i, measured in enumerate(np.isfinite(obs)):
        ordered = distance[:, measured].argsort(1, kind="quicksort")
        rank[i, :, : measured.sum()] = np.flatnonzero(measured)[ordered]
    n = np.isfinite(obs).sum(-1)
    empty = np.full(rank.shape[:2] + (4,), -1)
    last = np.take_along_axis(rank, n[:, None, None] - np.arange(1, 5), axis=2)
    removed = np.stack([empty, rank[:, :, :4], rank[:, :, 24:28], last])
    t, m, s = rank.shape
    counts = np.isfinite(z[hours[:, None] + np.arange(-336, 1)]).sum(1)
    out = dict(ix=ix, removed=removed, rank=rank.astype("i2"))
    for name in ["removed_sum", "removed_km", "near_km", "kriging", "idw"]:
        out[name] = np.zeros((len(TAGS), t, m))
    for step, ids in enumerate(removed):
        for j in range(t):
            observed = np.broadcast_to(np.isfinite(obs[j]), (m, s)).copy()
            if step:
                assert (ids[j] >= 0).all() and (ids[j] < s).all()
                assert np.take_along_axis(observed, ids[j], 1).all()
                assert np.min(np.diff(np.sort(ids[j]), axis=1)) > 0
                out["removed_sum"][step, j] = counts[j, ids[j]].sum(1)
                out["removed_km"][step, j] = np.take_along_axis(
                    distance, ids[j], axis=1
                ).mean(1)
                np.put_along_axis(observed, ids[j], False, axis=1)
            assert (observed.sum(1) == n[j] - 4 * (step > 0)).all()
            order = rank[j, :, : n[j]]
            keep = np.take_along_axis(observed, order, axis=1)
            best = order[keep].reshape(m, -1)[:, :24]
            km = np.take_along_axis(distance, best, axis=1)
            out["near_km"][step, j] = km[:, 0]
            system = cov[best[:, :, None], best[:, None, :]]
            k = np.exp(-km / 250)
            v = np.linalg.solve(system, np.stack([k, np.ones_like(k)], -1))
            a, b = v[..., 0], v[..., 1]
            w = a + b * (1 - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True)
            out["kriging"][step, j] = (
                w * np.take_along_axis(lift, best, 1) * obs[j, best]
            ).sum(1)
            weights = observed / (distance**2 + 25)
            out["idw"][step, j] = (
                (weights * lift) @ np.nan_to_num(obs[j]) / weights.sum(1)
            )
    with np.load(BASELINES) as a:
        for k in ("idw", "kriging"):
            np.testing.assert_allclose(out[k][0], a[k][ix], atol=1e-9, rtol=1e-11)
    for p in (2, 3):
        np.testing.assert_array_equal(out["near_km"][p], out["near_km"][0])
        np.testing.assert_array_equal(out["kriging"][p], out["kriging"][0])
    assert np.all(out["near_km"][1] > out["near_km"][0])
    assert not (STORE / "verification").exists()
    ROOT.mkdir(exist_ok=True, parents=True)
    if not PATH.exists():
        np.savez(PATH, **out)
    with np.load(PATH) as f:
        for k, v in out.items():
            np.testing.assert_array_equal(f[k], v)
    report = dict(
        roles=TAGS,
        shape=list(removed.shape),
        origins=len(ix),
        median_nearest=np.median(out["near_km"], axis=(1, 2)).tolist(),
        mean_removed_distance=out["removed_km"].mean((1, 2)).tolist(),
        mean_removed_observations=out["removed_sum"].mean((1, 2)).tolist(),
        current_removed=[0, 4, 4, 4],
        data=digest(PATH),
        baseline=digest(BASELINES),
        plan=digest(HERE / "removal_plan.json"),
        code=digest(HERE / "removal.py"),
        packed=read(HERE / "reference_snapshot.json")["packed"],
    )
    dump(ROOT / "plan.json", report)
    print(report, flush=True)
    return ix, removed


def inference(model, sample, ix, removed, batch, smoke):
    import torch as t
    from predict import t as torch

    assert t is torch and not t.is_grad_enabled()
    z = t.as_tensor(sample["z"], device="cuda", dtype=t.float32)
    g = t.as_tensor(sample["g"], device="cuda", dtype=t.float32).expand(batch, -1, -1)
    q = t.as_tensor(sample["q"], device="cuda", dtype=t.float32)
    t0 = sample["ts"][ix]
    ntime, nloc = len(t0), len(q)
    phase, dt, site = np.indices((len(TAGS), ntime, nloc)).reshape(3, -1)
    raw = np.column_stack([t0[dt], site, removed[phase, dt, site]])
    if smoke:
        raw = raw.reshape(len(TAGS), -1, 6)[:, : batch * 2].reshape(-1, 6)
    order = np.pad(raw, ((0, -len(raw) % batch), (0, 0)), mode="edge")
    blocks = t.as_tensor(order, device="cuda", dtype=t.int64).reshape(-1, batch, 6)
    selector = blocks[0].clone()
    offsets = t.arange(-336, 1, device="cuda") - int(sample["start"])
    ids = t.arange(len(sample["g"]), device="cuda")

    def step():
        h = selector[:, 0]
        active = (selector[:, 2:, None] != ids[None, None, :]).all(1)
        history = z[h[:, None] + offsets].transpose(1, 2).contiguous()
        x = history.masked_fill(~active[:, :, None], float("nan"))
        query = q[selector[:, 1], None, :]
        return model(x, g, query, active, h)[0][:, 0] * 45 + 80

    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            step()
    t.cuda.current_stream().wait_stream(stream)
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        output = step()
    result = t.empty((len(blocks), batch, 7), device="cuda", dtype=t.float32)
    tic = monotonic()
    for i, rows in enumerate(blocks):
        selector.copy_(rows)
        graph.replay()
        result[i].copy_(output)
        if i % 1000 == 999:
            t.cuda.synchronize()
            print(i + 1, len(blocks), round(monotonic() - tic, 1), flush=True)
    t.testing.assert_close(step(), output, atol=0.001, rtol=1e-5)
    values = result.flatten(0, 1).cpu().numpy()[: len(raw)]
    assert np.isfinite(values).all()
    return (
        values.reshape(len(TAGS), -1, 7)
        if smoke
        else values.reshape(len(TAGS), ntime, nloc, 7)
    )


def issue(smoke, batch):
    import torch as t
    from predict import load, SEEDS, PRED

    sample = inputs()
    check = read(ROOT / "plan.json")
    assert check["code"] == digest(HERE / "removal.py") and check["data"] == digest(
        PATH
    )
    with np.load(PATH) as f:
        ix, removed = f["ix"], f["removed"]
    for seed in SEEDS:
        path = ROOT / f"continued_{seed}.npz"
        receipt = path.with_suffix(".json")
        if not smoke and receipt.exists():
            previous = read(receipt)
            assert (
                previous["data"] == digest(path) and previous["code"] == check["code"]
            )
            continue
        assert not (STORE / "verification").exists()
        tic = monotonic()
        model, weights = load("continued", seed)
        with t.inference_mode():
            data = inference(model, sample, ix, removed, batch, smoke)
        with np.load(PRED / path.name) as v:
            ref = v["p"][ix]
        residual = np.abs(
            ref.reshape(-1, 7)[: data[0].size // 7] - data[0].reshape(-1, 7)
        )
        stats = np.quantile(residual, [0.5, 0.95, 0.999, 1]).tolist()
        print(
            seed,
            data.shape,
            "single vs batched query",
            stats,
            "changes",
            np.abs(data - data[:1]).reshape(4, -1).mean(1),
            round(monotonic() - tic, 1),
            flush=True,
        )
        if smoke:
            del model
            t.cuda.empty_cache()
            continue
        if not path.exists():
            np.savez(path, p=data)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["p"], data)
        assert stats[2] < 0.025 and stats[3] < 0.25
        dump(
            receipt,
            dict(
                data=digest(path),
                seed=seed,
                weights=weights,
                shape=list(data.shape),
                difference_quantiles_mm=stats,
                plan=digest(PATH),
                code=check["code"],
                batch=batch,
                export=digest(WORK / "core/wet_field.py"),
                predict=digest(HERE / "predict.py"),
                packed=check["packed"],
            ),
        )
        del model
        t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["design", "smoke", "issue"])
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.operation == "design":
        design(inputs())
    else:
        issue(args.operation == "smoke", args.batch)
