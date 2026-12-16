"""P4 conditional Gaussian kernel screen. No update to the frozen Joint network."""

import hashlib, json, sys
from pathlib import Path
import torch as T
import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
run = root / "tongji_v3/formal_01"
cfg = json.loads((run / "contract.json").read_bytes())
geo = np.load(root / "data_v1/geometry.npz")
meta = pd.read_csv(
    root / "data_v1/split.csv", dtype={"station": str}, keep_default_na=False
).set_index("station")
T.set_num_threads(2)
T.backends.cuda.matmul.allow_tf32 = False


def gpu(x):
    return T.as_tensor(x, dtype=T.float32, device="cuda")


def kernel(d, h, kind, r):
    x = d / r
    if kind == "raw":
        return T.ones_like(x)
    if kind == "gc":
        a = x.clamp(max=2)
        return T.where(
            a <= 1,
            1 - 5 * a**2 / 3 + 5 * a**3 / 8 + a**4 / 2 - a**5 / 4,
            4
            - 5 * a
            + 5 * a**2 / 3
            + 5 * a**3 / 8
            - a**4 / 2
            + a**5 / 12
            - 2 / (3 * a.clamp_min(1)),
        ).clamp_min(0) * (x < 2)
    if kind == "gauss":
        return T.exp(-0.5 * x * x)
    if kind == "height":
        return T.exp(-0.5 * (x * x + (h / 1000) ** 2))
    if kind == "adaptive":
        size = (d.sort(1).values[:, 4] / 100).clamp(0.5, 2) * r
        s = size[:, None] ** 2 + size[None, :] ** 2
        return (
            2
            * size[:, None]
            * size[None, :]
            / s
            * T.exp(-(d**2) / s - 0.5 * (h / 1000) ** 2)
        )
    raise ValueError(kind)


def grid():
    yield ("raw", 1, 0, 0)
    for kind in ["gauss", "gc", "height", "adaptive"]:
        for r in [30, 75, 150, 300]:
            for tau in [0, 3, 9]:
                yield (kind, r, tau, 0)
    for r in [30, 75, 150, 300]:
        for tau in [3, 9]:
            for alpha in [0.5, 1]:
                yield ("gauss", r, tau, alpha)


def family(k, r, t, a):
    if a == 1:
        return "distance"
    if a:
        return "blend"
    if k == "raw":
        return "raw"
    if k in ("adaptive", "height"):
        return k
    return "time" if t else k


def name(spec):
    return "_".join(map(str, spec))


def evaluate(dev, specs):
    if dev:
        ids = geo["dev_ids"]
    else:
        ids = geo["train_ids"][cfg["split"]["calibration"]]
    m = meta.loc[ids]
    groups = m.physical_group.to_numpy()
    folds = np.array_split(
        np.random.default_rng(1215).permutation(np.unique(groups)), 5
    )
    xy = gpu(m[["x", "y"]].to_numpy() / 1000)
    dist = T.linalg.vector_norm(xy[:, None] - xy[None, :], dim=2)
    height = gpu(m.height.to_numpy())
    hh = height[:, None] - height[None, :]
    mats = {}
    for kind, r, tau, alpha in specs:
        if (kind, r) in mats:
            continue
        K = kernel(dist, hh, kind, r)
        assert np.linalg.eigvalsh(K.cpu().double().numpy()).min() > -2e-5
        mats[kind, r] = K
    rows = []
    for seed in [17, 42]:
        sha = hashlib.sha256(
            (run / f"checkpoints/joint_off_factor_{seed}/best.pt").read_bytes()
        ).hexdigest()
        for layout in [1, 4, 7]:
            file = f"{seed}_{layout}_0.npz" if dev else f"cal_p4_{seed}_{layout}.npz"
            f = np.load(root / "assim_1215" / file)
            assert str(f["sha"]) == sha
            if dev:
                assert np.array_equal(f["origins"], cfg["origins"])
                ref = np.load(run / f"checkpoints/joint_off_mean_{seed}/errors.npz")
                np.testing.assert_allclose(f["e"], ref["errors"][layout], atol=0.002)
            else:
                assert f["origins"].max() + 6 < np.datetime64("2019-01-01", "h").astype(
                    int
                )
            e, u, d = [gpu(f[k]) for k in ("e", "u", "d")]
            var = u.square().sum(-1) + d.square()
            sd = var.sqrt()
            pred = {name(s): [T.empty_like(e), T.empty_like(e)] for s in specs}
            idw = T.empty_like(e)
            for fold in folds:
                q = np.flatnonzero(np.isin(groups, fold))
                src = np.flatnonzero(~np.isin(groups, fold))
                assert not set(groups[q]) & set(groups[src])
                valid = np.isfinite(f["e"][:, src, 0])
                for i, g in enumerate(groups[src]):
                    same = groups[src[:i]] == g
                    if same.any():
                        valid[:, i] &= ~valid[:, :i][:, same].any(1)
                assert valid.sum(1).min() >= 4
                ok = gpu(valid)
                obs = e[:, src, 0].nan_to_num() * ok
                ds = dist[q][:, src]
                near = T.topk(
                    ds[None].masked_fill(~ok[:, None].bool(), T.inf), 4, largest=False
                )
                weight = near.values.clamp_min(0.1) ** -2
                innov = (
                    weight * obs[:, None].expand(-1, len(q), -1).gather(2, near.indices)
                ).sum(2) / weight.sum(2)
                idw[:, q] = e[:, q] - innov[:, :, None] * 2 ** (-gpu(np.arange(7)) / 2)
                a = u[:, src, 0] * ok[:, :, None]
                b = u[:, q].flatten(1, 2)
                C = a @ a.transpose(1, 2) + T.diag_embed(
                    d[:, src, 0] ** 2 * ok + 1 - ok
                )
                B = b @ a.transpose(1, 2)
                so = sd[:, src, 0] * ok
                sq = sd[:, q].flatten(1, 2)
                I = T.eye(len(src), device="cuda")
                if dev or sys.argv[1:] == ["controls"]:
                    # Extra controls after opening 2019: same four donors as IDW.
                    ix = gpu(src).long()[near.indices]
                    it = T.arange(len(e), device="cuda")[:, None, None]
                    us = u[it, ix, 0]
                    ds4 = sd[it, ix, 0]
                    D4 = d[it, ix, 0]
                    es = e[it, ix, 0]
                    taper = mats["gauss", 150]
                    k4 = taper[ix[:, :, :, None], ix[:, :, None, :]]
                    kq = taper[gpu(q).long()[None, :, None], ix]
                    E = T.eye(4, device="cuda")
                    for alpha, tag in [
                        (0.5, "blend4"),
                        (1.0, "distance4"),
                        (0.0, "learned4"),
                    ]:
                        C4 = (1 - alpha) * (
                            us @ us.transpose(2, 3) + T.diag_embed(D4**2)
                        ) + alpha * (
                            0.95 * ds4[:, :, :, None] * ds4[:, :, None, :]
                            + 0.05 * T.diag_embed(ds4**2)
                        )
                        B4 = (1 - alpha) * (
                            u[:, q] @ us.transpose(2, 3)
                        ) + alpha * 0.95 * sd[:, q, :, None] * ds4[:, :, None, :]
                        B4 = (
                            B4
                            * kq[:, :, None, :]
                            * T.exp(-gpu(np.arange(7)) / 9)[None, None, :, None]
                        )
                        K = T.linalg.solve(
                            C4 * k4 + E * 1e-5, B4.transpose(2, 3)
                        ).transpose(2, 3)
                        if tag not in pred:
                            pred[tag] = [T.empty_like(e), T.empty_like(e)]
                        pred[tag][0][:, q] = e[:, q] - (K @ es[:, :, :, None]).squeeze(
                            -1
                        )
                        pred[tag][1][:, q] = var[:, q] - (K * B4).sum(-1)
                spatial = {}
                for spec in specs:
                    kind, r, tau, alpha = spec
                    key = (kind, r, alpha)
                    if key not in spatial:
                        K = mats[kind, r]
                        co = C
                        bo = B
                        if alpha:
                            co = (1 - alpha) * C + alpha * (
                                0.95 * so[:, :, None] * so[:, None, :]
                                + T.diag_embed(0.05 * so**2 + 1 - ok)
                            )
                            bo = (1 - alpha) * B + alpha * 0.95 * sq[:, :, None] * so[
                                :, None, :
                            ]
                        co = co * K[src][:, src]
                        bo = bo * K[q][:, src].repeat_interleave(7, 0)
                        L = T.linalg.cholesky(co + I * 1e-5)
                        V = T.linalg.solve_triangular(
                            L, bo.transpose(1, 2), upper=False
                        )
                        z = T.linalg.solve_triangular(L, obs[:, :, None], upper=False)
                        spatial[key] = (
                            (V.transpose(1, 2) @ z).reshape(-1, len(q), 7),
                            V.square().sum(1).reshape(-1, len(q), 7),
                        )
                    delta, reduce = spatial[key]
                    factor = T.exp(-gpu(np.arange(7)) / tau) if tau else 1.0
                    res, v = pred[name(spec)]
                    res[:, q] = e[:, q] - factor * delta
                    v[:, q] = var[:, q] - factor**2 * reduce
            pred["prior"] = (e, var)
            pred["idw4"] = (idw, None)
            for method, (err, v) in pred.items():
                x = err.cpu().numpy().astype(float)
                assert np.array_equal(np.isfinite(x), np.isfinite(f["e"]))
                if v is not None:
                    v = v.cpu().numpy().astype(float)
                    assert np.min(v) > 0
                for split, ix in (
                    [("dev", slice(None))]
                    if dev
                    else [("fit", slice(0, 60)), ("check", slice(60, None))]
                ):
                    xx = x[ix]
                    count = np.isfinite(xx).sum(0)
                    rmse = np.nanmean(
                        np.sqrt(
                            np.nansum(xx**2, axis=0) / np.where(count, count, np.nan)
                        ),
                        axis=0,
                    )
                    nll = crps = cover = np.full(7, np.nan)
                    if v is not None:
                        sigma = np.sqrt(v[ix])
                        a = xx / sigma
                        nll = np.nanmean(
                            0.5 * a * a + np.log(sigma) + 0.5 * np.log(2 * np.pi),
                            (0, 1),
                        )
                        crps = np.nanmean(
                            sigma
                            * (
                                a * (2 * ndtr(a) - 1)
                                + np.sqrt(2 / np.pi) * np.exp(-0.5 * a * a)
                                - 1 / np.sqrt(np.pi)
                            ),
                            (0, 1),
                        )
                        cover = np.nanmean(
                            np.where(np.isfinite(a), abs(a) < 1.644854, np.nan), (0, 1)
                        )
                    for h in range(7):
                        rows.append(
                            [
                                split,
                                seed,
                                layout,
                                method,
                                h,
                                rmse[h],
                                nll[h],
                                crps[h],
                                cover[h],
                            ]
                        )
                if dev or sys.argv[1:] == ["controls"]:
                    store.setdefault(method, []).append(x)
            print(seed, layout, flush=True)
    return pd.DataFrame(
        rows, columns="split seed layout method h rmse nll crps cover".split()
    )


store = {}
if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        specs = list(grid())
        df = evaluate(False, specs)
        df.to_csv(out / "calibration.csv", index=False)
        means = df.query("h>0 and split=='fit'").groupby("method").nll.mean()
        chosen = {}
        for s in specs:
            key = family(*s)
            if key not in chosen or means[name(s)] < means[name(chosen[key])]:
                chosen[key] = s
        (out / "frozen.json").write_text(json.dumps(chosen, indent=2))
        print(chosen)
    elif sys.argv[1:] == ["controls"]:
        evaluate(False, [["gauss", 150, 9, 0.5]])
        np.savez(root / "assim_1215/p4_control_cal.npz", **store)
    elif sys.argv[1:] == ["dev"]:
        chosen = json.loads((out / "frozen.json").read_text())
        df = evaluate(True, list(chosen.values()) + [["gauss", 150, 9, 1]])
        df.to_csv(out / "scores.csv", index=False)
        print(
            df.query("h>0")
            .groupby("method")[["rmse", "nll", "crps", "cover"]]
            .mean()
            .round(4)
        )
        np.savez(root / "assim_1215/p4_errors.npz", **store)
