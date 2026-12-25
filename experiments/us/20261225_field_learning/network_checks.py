"""Audit invariance claims on reference observations and query geometry only.

Use a serial CPU execution path and float64 independent linear systems. A permutation
can cross the k-th neighbour when two stations share a position. The native and
one-code-masked settings are both retained.
"""

import argparse
import time
import numpy as np
import pandas as pd
import torch as t
from domain import HERE, WORK, inputs, digest, read, dump, table
from predict import load
from assess_law import fitted_ml, build
from field_law import dense
from innovations import trajectory

TAGS = ("111", "continued", "full_relative", "attention")
SEEDS = (17, 42)


def check_update(obs, active, prior, msg, first, features):
    """Solve the observation-space Gaussian conditional update independently."""
    ref = prior[..., 2:].double().numpy()
    valid = msg[..., 99].bool().numpy()
    allowed = active & obs[..., -1].isfinite() & obs[..., -169:-1].isfinite().any(-1)
    np.testing.assert_array_equal(allowed.numpy(), valid)
    z = (45 * msg[..., 96].double() / msg[..., 98].double() / 20.0).numpy()
    F = ref * np.sqrt(0.9 / (1 + np.square(ref).sum(-1, keepdims=True)))
    scale, _, probe = first[2]
    q = probe[:, :, 1].double().numpy()
    u = scale[:, :, 1].double().numpy()
    v = features.double().numpy()
    rows = []
    for k, m in enumerate(valid):
        mat = F[k, m]
        var = 1.0 - np.square(mat).sum(1)
        P = mat @ mat.T + np.diag(var)
        data = mat @ q[k].T
        solution = np.linalg.solve(P, np.column_stack([z[k, m], data]))
        shift = u[k] * (data.T @ solution[:, 0])
        reduction = (data * solution[:, 1:]).sum(0)
        direct = np.eye(16) + (mat.T / var[None]) @ mat
        eigen = np.linalg.eigvalsh(direct)
        rows.append(
            dict(
                references=int(m.sum()),
                min_diagonal=var.min(),
                condition=eigen.max() / eigen.min(),
                residual_bound=(1 - eigen.min() / np.linalg.norm(direct)) ** 8192,
                gain_abs=float(abs(shift).max()),
                gain_error=float(abs(shift[:, None] - 45 * v[k, :, :, 3]).max()),
                reduction_min=reduction.min(),
                reduction_max=reduction.max(),
                reduction_error=float(abs(reduction[:, None] - v[k, :, :, 4]).max()),
            )
        )
    return rows


def audit_joint(q, g, mask, r, f, subset):
    """Check the same-site marginals and restriction in the spatial replacement."""
    fitted = fitted_ml()
    x = build(g, q, mask[None], fitted)(0)["field_ml"]
    z = build(g, q[subset], mask[None], fitted)(0)["field_ml"]
    expected = x[:, subset][:, :, subset]
    kernel_error = float(np.max(abs(z - expected)))
    H = trajectory(f, r)
    root = np.linalg.cholesky(H)
    local = np.linalg.cholesky(trajectory(f, r, local=True))
    members = np.arange(len(q) * 7).reshape(len(q), 7)[subset].ravel()
    y = dense(root, x)
    first = y[members][:, members]
    second = dense(root[subset], z)
    original = dense(local[subset], features=f[subset])
    i = np.arange(len(subset))
    obs = lambda v: v.reshape(len(i), 7, len(i), 7)[i, :, i, :]
    err = float(np.max(abs(obs(second) - obs(original))))
    return dict(
        kernel_error=kernel_error,
        restriction_error=float(np.abs(first - second).max()),
        trajectory_error=err,
        min_kernel_eigen=float(np.linalg.eigvalsh(x).min()),
        min_original_eigen=float(np.linalg.eigvalsh(original).min()),
        min_subset_eigen=float(np.linalg.eigvalsh(second).min()),
    )


def output(pred):
    return tuple(a.double().numpy() for a in (45 * pred[0] + 80, *pred[2]))


def observe(model, sample, ix, tag, seed):
    rng = np.random.default_rng(53182 + int(ix[0]))
    ts = sample["ts"][ix]
    h = t.as_tensor(ts)
    x = (
        t.tensor(sample["z"][ts[:, None] - int(sample["start"]) + np.arange(-336, 1)])
        .transpose(1, 2)
        .contiguous()
    )
    g = t.tensor(sample["g"]).expand(len(h), -1, -1)
    q = t.tensor(sample["q"]).expand(len(h), -1, -1)
    m = t.ones(g.shape[:2], dtype=t.bool)
    order = t.tensor(rng.permutation(len(g[0])))
    subset = t.tensor(rng.choice(len(q[0]), 16, False))
    shuffle = t.tensor(rng.permutation(len(q[0])))
    changes = []
    solves = []
    checks = []

    def predict(xx=x, gg=g, qq=q, mm=m, own=None):
        return output(model(xx, gg, qq, mm, h, own))

    if tag != "attention":
        results = []
        cache = {}
        original = model.predict

        def record(*args):
            val = original(*args)
            results.append(val)
            return val

        model.predict = record

        def track(name):
            def capture(module, args, output):
                cache[name] = output if name == "prior" else args[0]

            return capture

        hooks = [
            layer.register_forward_hook(track(n))
            for layer, n in (
                (model.prior_head, "prior"),
                (model.inject, "msg"),
                (model.update, "update"),
            )
        ]
        main = predict()
        for hook in hooks:
            hook.remove()
        model.predict = original
        solves = check_update(
            x, m, cache["prior"], cache["msg"], results[0], cache["update"]
        )
        for row in solves:
            row["iteration_max"] = float(model.inverse_error)
        if tag == "continued":
            for i in range(len(h)):
                checks.append(
                    audit_joint(
                        q[i].double().numpy(),
                        g[i].double().numpy(),
                        x[i, :, -1].isfinite().numpy(),
                        main[2][i],
                        main[3][i],
                        subset.numpy(),
                    )
                )
    else:
        main = predict()

    def compare(name, a, b, pick=slice(None)):
        err = [np.abs(u[:, pick] - v) for u, v in zip(a, b)]
        changes.append(
            dict(
                case=name,
                mean_mm=err[0].mean(),
                max_mm=err[0].max(),
                sigma=err[1].max(),
                rho=err[2].max(),
                factor=err[3].max(),
                large=int((err[0] > 0.01).sum()),
                total=err[0].size,
            )
        )

    compare("query_subset", main, predict(qq=q[:, subset]), subset.numpy())
    compare("query_order", main, predict(qq=q[:, shuffle]), shuffle.numpy())
    compare("arbitrary_own", main, predict(own=t.full((*q.shape[:2], 337), -370.0)))
    compare("reference_order", main, predict(x[:, order], g[:, order], q, m[:, order]))
    without = m.clone()
    without[:, np.flatnonzero(sample["refs"] == "GOLD")] = False
    y = x.masked_fill(~without[..., None], float("nan"))
    dedup = predict(y, g, q, without)
    compare(
        "order_without_gold",
        dedup,
        predict(y[:, order], g[:, order], q, without[:, order]),
    )
    translate = t.tensor([0.75, -0.42, 0, 0, 0, 0, 0, 0])
    compare(
        "translated_without_gold",
        dedup,
        predict(y, g + translate, q + translate, without),
    )
    artificial = m.clone()
    artificial[:, order[:30]] = False
    clear = x.masked_fill(~artificial[..., None], float("nan"))
    noisy = x.masked_fill(~artificial[..., None], 1972.0)
    compare(
        "masked_readings",
        predict(clear, g, q, artificial),
        predict(noisy, g, q, artificial),
    )
    for block in (solves, checks):
        for index, row in zip(ix, block):
            row["issue_index"] = int(index)
    for block in (changes, solves, checks):
        for row in block:
            row.update(model=tag, seed=seed, start=int(ix[0]))
    return changes, solves, checks


@t.inference_mode()
def run(check=False):
    data = inputs()
    t.set_num_threads(2)
    indices = np.linspace(0, len(data["ts"]) - 1, 24, dtype=int)
    records = [[], [], []]
    weights = {}
    for name in TAGS:
        for seed in (SEEDS[:1] if check else SEEDS):
            tic = time.monotonic()
            model, sha = load(name, seed, "cpu")
            weights[f"{name}_{seed}"] = sha
            for batch in (indices[:3] if check else indices).reshape(-1, 3):
                for part, rows in zip(records, observe(model, data, batch, name, seed)):
                    part.extend(rows)
            print(name, seed, round(time.monotonic() - tic, 2), flush=True)
    changes, solves, checks = map(pd.DataFrame, records)
    summary = (
        changes.groupby(["model", "case"])
        .agg(
            mean_mm=("mean_mm", "mean"),
            max_mm=("max_mm", "max"),
            sigma=("sigma", "max"),
            rho=("rho", "max"),
            factor=("factor", "max"),
            large=("large", "sum"),
            total=("total", "sum"),
        )
        .reset_index()
    )
    print(summary.round(6).to_string(index=False))
    print(solves.select_dtypes("number").max(), checks.select_dtypes("number").max())
    assert (
        solves.reduction_min.min() >= -1.0e-7 and solves.reduction_max.max() <= 0.9001
    )
    assert solves.gain_error.max() < 0.005 and solves.reduction_error.max() < 1.0e-4
    assert checks.min_kernel_eigen.min() >= 0.01 - 1.0e-8
    assert checks.min_subset_eigen.min() > 0 and checks.min_original_eigen.min() > 0
    assert (
        checks[["trajectory_error", "restriction_error", "kernel_error"]].values.max()
        < 1.0e-10
    )
    if check:
        return
    for file, df in (
        ("mechanical_checks", summary),
        ("conditional_update", solves),
        ("restriction_checks", checks),
    ):
        table(HERE / (file + ".csv"), df)
    dump(
        HERE / "network_checks.json",
        dict(
            torch=str(t.__version__),
            device="cpu",
            seeds=list(SEEDS),
            indices=indices.tolist(),
            batch=3,
            hours="337 through the nominal issue inclusive",
            code=digest(HERE / "network_checks.py"),
            input=read(HERE / "reference_snapshot.json")["packed"],
            core=digest(WORK / "core/wet_field.py"),
            weights=weights,
            subset=16,
            query_count=150,
            reference_count=182,
            cutoff_mm=0.01,
            notes="Errors under coordinate translation are expected for absolute-coordinate encoders. The last experiment replaces masked readings at 30 references. Output differences concern numerical invariance, not verification errors.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
