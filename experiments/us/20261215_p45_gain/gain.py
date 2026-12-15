"""Masked local updates on frozen Joint forecasts, no neural retraining."""

from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
cache = root / "assim_1215"
run = root / "tongji_v3/formal_01"
cfg = json.loads((run / "contract.json").read_bytes())
geo = np.load(root / "data_v1/geometry.npz")
hours = np.load(root / "data_v1/hours.npy")
train = np.load(root / "data_v1/train.npy", mmap_mode="r")[:, :, 0]
meta = pd.read_csv(
    root / "data_v1/split.csv", dtype={"station": str}, keep_default_na=False
).set_index("station")
arms = ["idw", "distance", "blend", "geometry", "state", "edges", "edges_state"]


def read(dev, seed):
    ids = geo["dev_ids"] if dev else geo["train_ids"][cfg["split"]["calibration"]]
    stations = meta.loc[ids]
    groups = stations.physical_group.to_numpy()
    folds = np.array_split(
        np.random.default_rng(1215).permutation(np.unique(groups)), 5
    )
    xy = stations[["x", "y"]].to_numpy() / 1000
    height = stations.height.to_numpy()
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    history = np.load(cache / ("p4_errors.npz" if dev else "p4_control_cal.npz"))
    old = {
        k: history[k][0 if seed == 17 else 3 : 3 if seed == 17 else 6]
        for k in ["prior", "idw4", "distance4", "blend4"]
    }
    samples = []
    sha = hashlib.sha256(
        (run / f"checkpoints/joint_off_factor_{seed}/best.pt").read_bytes()
    ).hexdigest()
    for layout, i in enumerate([1, 4, 7]):
        path = f"{seed}_{i}_0.npz" if dev else f"cal_p4_{seed}_{i}.npz"
        f = np.load(cache / path)
        assert str(f["sha"]) == sha
        e = f["e"].astype(float)
        np.testing.assert_allclose(e, old["prior"][layout])
        t = f["origins"] - hours[0]
        assert np.all(np.diff(hours) == 1) and min(t) >= 6
        yr = np.datetime64("2019-01-01", "h").astype(int)
        assert (
            (min(f["origins"]) >= yr and max(f["origins"]) + 6 < yr + 8760)
            if dev
            else max(f["origins"]) + 6 < yr
        )
        key = list(cfg["split"]["layouts"])[i]
        c = np.array(cfg["split"]["layouts"][key])
        assert set(c) <= set(cfg["split"]["fit"]) and key.endswith("0.2")
        cc = geo["train"][c, :2] * 1000
        W = np.exp(-np.linalg.norm(xy[:, None] - cc[None], axis=2) / 100)
        delta = train[t[:, None], c] - train[t[:, None] - 3, c]
        den = np.isfinite(delta) @ W.T
        activity = np.nan_to_num(abs(delta)) @ W.T / den.clip(1e-8)
        obsfrac = den / W.sum(1)
        std = np.sqrt(np.square(f["u"]).sum(-1) + f["d"] ** 2)
        donors = np.empty((*e.shape[:2], 4), int)
        for fold in folds:
            q = np.flatnonzero(np.isin(groups, fold))
            src = np.flatnonzero(~np.isin(groups, fold))
            for j in range(len(t)):
                ok = src[np.isfinite(e[j, src, 0])]
                ix = ok[np.unique(groups[ok], return_index=True)[1]]
                donors[j, q] = ix[np.argsort(dist[np.ix_(q, ix)], axis=1)[:, :4]]
        assert not (groups[donors] == groups[None, :, None]).any()
        r = dist[np.arange(len(ids))[None, :, None], donors].clip(0.1)
        dz = (height[None, :, None] - height[donors]) / 1000
        wt = r**-2
        wt /= wt.sum(-1, keepdims=True)
        obs = e[np.arange(len(t))[:, None, None], donors, 0]
        correction = (wt * obs).sum(-1)
        assert np.isfinite(correction).all()
        np.testing.assert_allclose(
            e - correction[..., None] * 2 ** (-np.arange(7) / 2),
            old["idw4"][layout],
            atol=0.003,
        )
        geom = np.stack(
            [
                np.log1p(r[..., 0] / 10),
                np.log1p(r[..., 3] / 50),
                (wt * abs(dz)).sum(-1),
                (wt * dz).sum(-1),
                np.log1p(stations.coast_km.to_numpy()[None, :] / 50) + r[..., 0] * 0,
            ],
            -1,
        )
        weather = np.stack(
            [
                np.log1p(activity),
                obsfrac,
                np.log1p(abs(correction)),
                np.log1p(obs.std(-1)),
                np.log(std[..., 0]),
            ],
            -1,
        )
        # Innovation basis uses observed donor errors only.
        features = [
            correction[..., None],
            correction[..., None] * geom,
            correction[..., None] * weather,
        ]
        edge = np.stack(
            [
                obs.mean(-1),
                (obs * np.exp(-r / 50)).mean(-1),
                (obs * np.exp(-r / 150)).mean(-1),
                (obs * wt * np.exp(-abs(dz))).sum(-1),
                (obs * wt * dz).sum(-1),
            ],
            -1,
        )
        features.append(edge)
        samples.append((e, *features, np.concatenate([geom, weather], -1), std))
    y, base, g, s, edge, cond, std = map(np.stack, zip(*samples))
    # For archived P4 baselines, differencing cancels the target exactly on scored records.
    X = {
        "idw": base,
        "distance": np.nan_to_num(y - old["distance4"]),
        "blend": np.nan_to_num(y - old["blend4"]),
    }
    for key, fs in [
        ("geometry", [g]),
        ("state", [g, s]),
        ("edges", [g, edge]),
        ("edges_state", [g, edge, s]),
    ]:
        X[key] = np.concatenate([base] + fs, -1)
    return y, X, cond, std


def design(X, arm, h):
    return X[arm][..., h : h + 1] if arm in ("blend", "distance") else X[arm]


def fit(y, X):
    weights = {}
    for a in arms:
        weights[a] = []
        for h in range(7):
            target = y[..., h]
            mask = np.isfinite(target)
            mat = design(X, a, h)[mask]
            penalty = np.diag(np.mean(mat**2, 0) * 0.002 + 1e-9)
            penalty[0, 0] = 0
            weights[a].append(
                np.linalg.solve(mat.T @ mat + len(mat) * penalty, mat.T @ target[mask])
            )
    return weights


def predict(y, X, b, a):
    return y - np.stack([design(X, a, h) @ v for h, v in enumerate(b[a])], -1)


def variance(err, cond, std, dynamic):
    # Log variance offset relative to frozen Joint scale; fit by marginal Gaussian NLL.
    mu = cond.mean((0, 1, 2))
    scale = cond.std((0, 1, 2)).clip(0.05)

    def make(x):
        u = ((x - mu) / scale).clip(-3, 3)
        return np.concatenate(
            [np.ones_like(u[..., :1]), u if dynamic else u[..., :0]], -1
        )

    a = make(cond)
    bs = []
    for h in range(7):
        ok = np.isfinite(err[..., h])
        y2 = (err[..., h][ok] / std[..., h][ok]) ** 2
        x = a[ok]

        def objective(b):
            v = x @ b
            z = y2 * np.exp(-v)
            reg = 0.01 * b
            reg[0] = 0
            return 0.5 * ((v + z).mean() + reg @ b), 0.5 * x.T @ (1 - z) / len(x) + reg

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
        assert result.success
        bs.append(result.x)
    return lambda c, sd: sd * np.exp(0.5 * (make(c) @ np.stack(bs, 1)).clip(-4, 4))


rows = []
cached = {}
ablations = []
parts = {}
stress = []
for seed in (17, 42):
    y, X, c, sd = read(False, seed)
    first = (slice(None), slice(60))
    ys = y[first]
    xs = {a: x[first] for a, x in X.items()}
    weights = fit(ys, xs)
    scales = {}
    for a in ["idw", "distance", "blend", "edges_state"]:
        err = predict(ys, xs, weights, a)
        for dynamic in (False, True):
            scales[a, dynamic] = variance(err, c[first], sd[first], dynamic)
    for split in ["check", "dev"]:
        if split == "check":
            yy, xx, cc, ss = (
                y[:, 60:],
                {a: x[:, 60:] for a, x in X.items()},
                c[:, 60:],
                sd[:, 60:],
            )
        else:
            yy, xx, cc, ss = read(True, seed)
        base_error = predict(yy, xx, weights, "blend")
        for tag, cols in {
            "fixed": [],
            "geo": [0, 1, 2, 3, 4],
            "activity": [5, 6],
            "innovation": [7, 8],
            "prior_sd": [9],
            "state": [5, 6, 7, 8, 9],
            "full": list(range(10)),
        }.items():
            cols = cols or [0]
            model = variance(
                predict(ys, xs, weights, "blend"),
                c[first][..., cols],
                sd[first],
                tag != "fixed",
            )
            sigma = model(cc[..., cols], ss)
            z = base_error / sigma
            prob = sigma * (
                z * (2 * ndtr(z) - 1)
                + np.sqrt(2 / np.pi) * np.exp(-z * z / 2)
                - 1 / np.sqrt(np.pi)
            )
            coverage = np.where(np.isfinite(z), abs(z) < 1.644854, np.nan)
            if tag in ("fixed", "full"):
                fast = cc[..., 5] >= np.quantile(c[first][..., 5], 0.75)
                far = cc[..., 0] >= np.log1p(3.0)
                for subset, mask in [
                    ("fast", fast),
                    ("quiet", ~fast),
                    ("near", ~far),
                    ("far", far),
                ]:
                    for h in range(1, 7):
                        ix = mask & np.isfinite(z[..., h])
                        stress.append(
                            [
                                split,
                                seed,
                                tag,
                                subset,
                                h,
                                ix.sum(),
                                prob[..., h][ix].mean(),
                                coverage[..., h][ix].mean(),
                                3.289708 * sigma[..., h][ix].mean(),
                            ]
                        )
            for l in range(3):
                for h in range(7):
                    valid = np.isfinite(z[l, ..., h])
                    ablations.append(
                        [
                            split,
                            seed,
                            l,
                            tag,
                            h,
                            np.nanmean(prob[l, ..., h]),
                            np.nanmean(coverage[l, ..., h]),
                            np.mean(3.289708 * sigma[l, ..., h][valid]),
                        ]
                    )
            if split == "dev":
                parts.setdefault(tag, []).append(np.nansum(prob, axis=2))
                if tag == "fixed":
                    parts.setdefault("n", []).append(np.isfinite(prob).sum(2))
        for a in arms:
            err = predict(yy, xx, weights, a)
            assert np.array_equal(np.isfinite(err), np.isfinite(yy))
            if split == "dev":
                cached.setdefault(a, []).append(err)
            count = np.isfinite(err).sum(1)
            rmse = np.nanmean(
                np.sqrt(np.nansum(err**2, 1) / np.where(count, count, np.nan)), 1
            )
            for dynamic in (False, True):
                if (a, dynamic) not in scales and dynamic:
                    continue
                crps = cov = nll = np.full_like(rmse, np.nan)
                if (a, dynamic) in scales:
                    sigma = scales[a, dynamic](cc, ss)
                    z = err / sigma
                    crps = np.nanmean(
                        sigma
                        * (
                            z * (2 * ndtr(z) - 1)
                            + np.sqrt(2 / np.pi) * np.exp(-z * z / 2)
                            - 1 / np.sqrt(np.pi)
                        ),
                        (1, 2),
                    )
                    cov = np.nanmean(
                        np.where(np.isfinite(z), abs(z) < 1.644854, np.nan), (1, 2)
                    )
                    nll = np.nanmean(
                        np.log(sigma) + 0.5 * z * z + 0.5 * np.log(2 * np.pi), (1, 2)
                    )
                for l in range(3):
                    for h in range(7):
                        rows.append(
                            [
                                split,
                                seed,
                                l,
                                a,
                                dynamic,
                                h,
                                rmse[l, h],
                                crps[l, h],
                                cov[l, h],
                                nll[l, h],
                            ]
                        )
df = pd.DataFrame(
    rows, columns="split seed layout arm dynamic_sd h rmse crps cover nll".split()
)
df.to_csv(out / "scores.csv", index=False)
print(
    df.query("h>0")
    .groupby(["split", "arm", "dynamic_sd"])[["rmse", "crps", "cover", "nll"]]
    .mean()
    .round(4)
)
np.savez(cache / "p45.npz", **cached)

ab = pd.DataFrame(
    ablations, columns="split seed layout variant h crps cover width90".split()
)
ab.to_csv(out / "ablation.csv", index=False)
print(
    ab.query("h>0")
    .groupby(["split", "variant"])[["crps", "cover", "width90"]]
    .mean()
    .round(4)
)
np.savez(cache / "p45parts.npz", **parts)

stress = pd.DataFrame(
    stress, columns="split seed type group h n crps cover width".split()
)
assert len(stress) == 192 and stress.notna().all().all()
stress.to_csv(out / "stress.csv", index=False)
print(
    stress.query("split=='dev'")
    .groupby(["group", "type"])[["crps", "cover", "width"]]
    .mean()
    .round(4)
)
