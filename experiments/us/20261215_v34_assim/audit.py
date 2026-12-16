"""Replay target-product conditioning, with no added measurement noise."""

import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import ndtr

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
cache = root / "assim_1215"
run = root / "tongji_v3/formal_01"
meta = pd.read_csv(
    root / "data_v1/split.csv", dtype={"station": str}, keep_default_na=False
).set_index("station")
g = np.load(root / "data_v1/geometry.npz")
group = meta.loc[g["dev_ids"]].physical_group.to_numpy()
xy = g["dev"][:, :2].astype(float) * 1000
dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
labels = np.unique(group)
folds = np.array_split(np.random.default_rng(1215).permutation(labels), 5)
rows = []
blocks = {}
for seed in (17, 42):
    ref = np.load(run / f"checkpoints/joint_off_mean_{seed}/errors.npz")
    sha = hashlib.sha256(
        (run / f"checkpoints/joint_off_factor_{seed}/best.pt").read_bytes()
    ).hexdigest()
    for layout in (1, 4, 7):

        def load(lag):
            f = np.load(cache / f"{seed}_{layout}_{lag}.npz")
            assert str(f["sha"]) == sha and np.array_equal(
                f["origins"], ref["origins"][int(lag > 0) :]
            )
            return [f[key].astype(float) for key in ("e", "u", "d")]

        e, u, d = load(0)
        np.testing.assert_allclose(e, ref["errors"][layout], atol=0.002)
        v = (u * u).sum(-1) + d * d

        def score(task, method, error, var=None):
            assert not np.isinf(error).any()
            count = np.isfinite(error).sum(0)
            rmse = np.nanmean(
                np.sqrt(np.nansum(error**2, 0) / np.where(count, count, np.nan)), 0
            )
            if var is not None:
                assert np.all(var > 0)
                sd = np.sqrt(var)
                a = error / sd
                crps = np.nanmean(
                    sd
                    * (
                        a * (2 * ndtr(a) - 1)
                        + np.sqrt(2 / np.pi) * np.exp(-a * a / 2)
                        - 1 / np.sqrt(np.pi)
                    ),
                    (0, 1),
                )
                cov = np.nanmean(
                    np.where(np.isfinite(a), abs(a) < 1.644854, np.nan), (0, 1)
                )
            else:
                crps = cov = np.full(7, np.nan)
            for h in range(7):
                if task != "neighbor" and h == 0:
                    continue
                rows.append(
                    [
                        seed,
                        layout,
                        task,
                        method,
                        h,
                        count[:, h].sum(),
                        rmse[h],
                        crps[h],
                        cov[h],
                    ]
                )
            if task in ("own", "neighbor") and method in (
                "prior",
                "cov",
                "decay",
                "nearest",
                "all",
            ):
                blocks.setdefault((task, method), []).append(error[:, :, 1:].copy())

        gain = (u * u[:, :, :1]).sum(-1) / v[:, :, :1]
        prior = np.where(np.isfinite(e[:, :, :1]), e, np.nan)
        postvar = v - gain**2 * v[:, :, :1]
        postvar[:, :, 0] = v[:, :, 0]
        decay = 2.0 ** (-np.arange(7) / 2)
        score("own", "prior", prior, v)
        score("own", "decay", e - e[:, :, :1] * decay)
        score("own", "cov", e - e[:, :, :1] * gain, postvar)
        old = {lag: load(lag)[0] for lag in (1, 3)}
        valid = np.isfinite(old[1] + old[3] + e[1:, :, :1])
        common = np.where(valid, e[1:], np.nan)
        score("delay", "prior", common)
        for lag, err in [(0, e[1:, :, :1]), *old.items()]:
            score("delay", f"age{lag}", common - err * decay * 2 ** (-lag / 2))
        # Each target is scored only when its entire physical group is held out.
        # Four folds supply new observations, one is withheld.
        errs = {
            name: np.empty_like(e)
            for name in ("nearest", "idw4", "cov", "4", "16", "64", "ridge", "all")
        }
        vars_ = {
            name: np.empty_like(v) for name in ("cov", "4", "16", "64", "ridge", "all")
        }
        for fold in folds:
            target = np.flatnonzero(np.isin(group, fold))
            for t in range(len(e)):
                available = np.flatnonzero(
                    ~np.isin(group, fold) & np.isfinite(e[t, :, 0])
                )
                _, first = np.unique(group[available], return_index=True)
                src = available[first]
                assert len(src) > 0 and not set(group[target]) & set(group[src])
                j = src[dist[np.ix_(target, src)].argmin(1)]
                a = u[t, target]
                b = u[t, src, 0]
                near = (a * u[t, j, 0, None]).sum(-1) / v[t, j, 0, None]
                errs["nearest"][t, target] = e[t, target] - decay * e[t, j, 0, None]
                errs["cov"][t, target] = e[t, target] - near * e[t, j, 0, None]
                vars_["cov"][t, target] = v[t, target] - near**2 * v[t, j, 0, None]
                # Low-rank Gaussian conditioning in factor space
                w = b / d[t, src, 0, None]
                mat = np.eye(w.shape[1]) + w.T @ w
                post = np.linalg.solve(mat, np.eye(len(mat)))
                beta = post @ w.T @ (e[t, src, 0] / d[t, src, 0])
                errs["all"][t, target] = e[t, target] - a @ beta
                vars_["all"][t, target] = d[t, target] ** 2 + ((a @ post) * a).sum(-1)
                order = src[dist[np.ix_(target, src)].argsort(axis=1)]
                for size in (4, 16, 64):
                    ix = order[:, :size]
                    h = u[t, ix, 0]
                    C = (
                        h @ h.transpose(0, 2, 1)
                        + np.eye(h.shape[1]) * d[t, ix, 0, None] ** 2
                    )
                    cross = a @ h.transpose(0, 2, 1)
                    K = np.linalg.solve(C, cross.transpose(0, 2, 1)).transpose(0, 2, 1)
                    errs[str(size)][t, target] = e[t, target] - (
                        K @ e[t, ix, 0, None]
                    ).squeeze(-1)
                    vars_[str(size)][t, target] = v[t, target] - (K * cross).sum(-1)
                    if size == 4:
                        dd = dist[target[:, None], ix].clip(0.1)
                        weights = dd ** (-2)
                        errs["idw4"][t, target] = (
                            e[t, target]
                            - decay
                            * ((weights * e[t, ix, 0]).sum(1) / weights.sum(1))[:, None]
                        )
                for name, extra in [("ridge", v[t, src, 0])]:
                    noise = np.sqrt(d[t, src, 0] ** 2 + extra)
                    wr = b / noise[:, None]
                    pp = np.linalg.inv(np.eye(wr.shape[1]) + wr.T @ wr)
                    errs[name][t, target] = e[t, target] - a @ (
                        pp @ wr.T @ (e[t, src, 0] / noise)
                    )
                    vars_[name][t, target] = d[t, target] ** 2 + ((a @ pp) * a).sum(-1)
                if t == 0:
                    dense = b @ b.T + np.diag(d[t, src, 0] ** 2)
                    np.testing.assert_allclose(
                        a @ beta,
                        (a @ b.T) @ np.linalg.solve(dense, e[t, src, 0]),
                        atol=1e-6,
                    )
        score("neighbor", "prior", e, v)
        for name, val in errs.items():
            assert np.array_equal(np.isfinite(val), np.isfinite(e))
            if name in ("4", "idw4", "ridge"):
                blocks.setdefault(("neighbor", name), []).append(val[:, :, 1:].copy())
            score("neighbor", name, val, vars_.get(name))
        print(seed, layout, flush=True)
df = pd.DataFrame(rows, columns="seed layout task method h n rmse crps cover90".split())
assert df.groupby(["seed", "layout", "task", "h"]).n.nunique().max() == 1
df.to_csv(out / "scores.csv", index=False)
s = df.groupby(["task", "method", "h"])[["rmse", "crps", "cover90"]].mean()
s.to_csv(out / "summary.csv")
print(s.rmse.unstack().round(3))
print(s.loc[(slice(None), slice(None), [1, 6]), :].dropna().round(3))
# Shared time blocks across layouts and seeds; no averaging of predictions.
w = np.vstack(
    [
        np.ones(45),
        np.random.default_rng(1215).multinomial(45, np.ones(45) / 45, size=1000),
    ]
)


def resample(series):
    a = np.stack(series, axis=1)
    assert a.shape == (180, 6, 223, 6)

    def sums(x):
        return (w @ x.reshape(45, 4, -1).sum(1)).reshape(len(w), 6, 223, 6)

    n = sums(np.isfinite(a))
    macro = np.nanmean(
        np.sqrt(sums(np.nan_to_num(a) ** 2) / np.where(n, n, np.nan)), 2
    ).mean(1)
    return np.stack([macro[:, 0], macro.mean(1), macro[:, -1]], 1)


b = {k: resample(x) for k, x in blocks.items()}
ci = []
for task, arm, refname in [
    ("own", "cov", "prior"),
    ("own", "cov", "decay"),
    ("neighbor", "4", "prior"),
    ("neighbor", "4", "idw4"),
    ("neighbor", "all", "prior"),
    ("neighbor", "cov", "prior"),
    ("neighbor", "idw4", "prior"),
]:
    delta = b[task, arm] - b[task, refname]
    for tag, x in zip(["F1", "F1-6", "F6"], delta.T):
        ci.append([task, arm, refname, tag, x[0], *np.quantile(x[1:], [0.025, 0.975])])
ci = pd.DataFrame(
    ci, columns=["task", "method", "reference", "lead", "delta", "lo", "hi"]
)
ci.to_csv(out / "intervals.csv", index=False)
print(ci.round(3).to_string(index=False))
