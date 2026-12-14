"""P1-P4: fit small calibration heads only. PYTHONPATH=src;."""

import torch
from torch import nn
from scipy.spatial.distance import cdist
from research.ground_field_v2.v31_smooth import pairs, crps
from research.ground_field_v2.v31_calibration import (
    np,
    pd,
    json,
    cache,
    out,
    folder,
    layouts,
    primary,
    seeds,
    cg,
    dg,
    td,
    threadpool_limits,
)

dest = out.with_name("20261214_heads")
dest.mkdir(exist_ok=True)
torch.set_num_threads(2)
ranges = np.array([10, 30, 100, 300])


def features(keys, dev):
    a = np.stack(
        [
            np.load(cache / f"k_{'dev' if dev else 'cal'}_{k}.npy")[..., 1:3]
            for k in keys
        ]
    )
    # Only log distance and absolute height gap, never the Kriging prediction
    z = np.broadcast_to(a[..., None, :], a.shape[:-1] + (7, 2))
    return np.concatenate(
        [z, np.broadcast_to(np.arange(7) / 6, z.shape[:-1])[..., None]], -1
    ).astype("f")


def fit(e, x, g, steps=500):
    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    t = lambda v: torch.as_tensor(v, dtype=torch.float32)

    def head(n):
        return nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, n))

    scale = head(1)
    mix = head(5)
    static = nn.Parameter(torch.zeros(7, 5))

    def sigma(x):
        return 2 + nn.functional.softplus(scale(x).squeeze(-1)) * 10

    def train(params, loss):
        opt = torch.optim.Adam(params, lr=0.015, weight_decay=0.0001)
        for step in range(steps):
            opt.zero_grad()
            l = loss()
            assert torch.isfinite(l)
            l.backward()
            opt.step()

    flat = np.flatnonzero(np.isfinite(e))
    xx = t(x.reshape(-1, 3))
    yy = t(e.ravel())

    def marginal():
        j = rng.choice(flat, 4096)
        s = sigma(xx[j])
        return (s.log() + 0.5 * (yy[j] / s) ** 2).mean()

    train(scale.parameters(), marginal)
    i, j, d = pairs(g, 50)
    delta = e[:, :, i] - e[:, :, j]
    good = np.flatnonzero(np.isfinite(delta))
    with torch.no_grad():
        ss = sigma(t(x))
    kernel = t(np.exp(-d[:, None] / ranges))

    def joint():
        a, b, p, h = np.unravel_index(rng.choice(good, 4096), delta.shape)
        u, v = i[p], j[p]
        su, sv = ss[a, b, u, h], ss[a, b, v, h]
        w = lambda z: z.softmax(-1)[..., :4]
        dynamic = (w(mix(t(x[a, b, u, h]))) * w(mix(t(x[a, b, v, h])))).sqrt()

        def loss(weights):
            rho = (weights * kernel[p]).sum(-1)
            var = (su**2 + sv**2 - 2 * su * sv * rho).clamp_min(0.01)
            return 0.5 * (var.log() + t(delta[a, b, p, h]) ** 2 / var).mean()

        return loss(dynamic) + loss(w(static[h]))

    train([static, *mix.parameters()], joint)
    bins = np.digitize(np.expm1(x[..., 0]) * 50, [50, 100, 200])
    table = np.stack(
        [
            (
                np.sqrt(np.nanmean(np.where(bins == b, e**2, np.nan), axis=(0, 1, 2)))
                if (bins == b).any()
                else np.full(7, np.nan)
            )
            for b in range(4)
        ]
    )
    const = np.sqrt(np.nanmean(e**2, axis=(0, 1, 2)))
    table = np.where(np.isfinite(table), table, const)

    @torch.no_grad()
    def apply(z):
        s = sigma(t(z)).numpy()
        w = mix(t(z)).softmax(-1).numpy()[..., :4]
        b = np.digitize(np.expm1(z[..., 0]) * 50, [50, 100, 200])
        return (
            np.broadcast_to(const, s.shape),
            table[b, np.arange(7)],
            s,
            static.softmax(-1).detach().numpy()[:, :4],
            w,
        )

    return apply


def evaluate(e, x, apply, g, meta, rows, reps, extra):
    const, bins, s, static, w = apply(x)
    i, j, d = pairs(g, 50)
    delta = e[:, :, i] - e[:, :, j]
    K = np.exp(-d[:, None] / ranges)
    fixed = 0.95 * np.exp(-d / 100)[None, None, :, None]
    stage = {
        "P0": (const, fixed),
        "P1": (bins, fixed),
        "P3diag": (s, 0),
        "P3fixed": (s, fixed),
        "P2": (s, (K @ static.T)[None, None]),
        "P4": (s, (np.sqrt(w[:, :, i] * w[:, :, j]) * K[:, None, :]).sum(-1)),
    }
    for name, (std, rho) in stage.items():
        su, sv = std[:, :, i], std[:, :, j]
        sd = np.sqrt(su**2 + sv**2 - 2 * su * sv * rho)
        assert np.isfinite(sd).all() and sd.min() > 0
        rec = dict(
            rmse=np.sqrt(np.nanmean(e**2, (0, 1, 2))),
            single=np.nanmean(crps(e, std), (0, 1, 2)),
        )
        for radius in (10, 50):
            mask = d < radius
            z = delta[:, :, mask]
            scale = sd[:, :, mask]
            val = crps(z, scale)
            rec[f"pair{radius}"] = np.nanmean(val, (0, 1, 2))
            rec[f"cov{radius}"] = np.nanmean(
                np.where(np.isfinite(z), abs(z) <= 1.644854 * scale, np.nan), (0, 1, 2)
            )
            rec[f"width{radius}"] = np.nanmean(
                np.where(np.isfinite(z), 3.289708 * scale, np.nan), (0, 1, 2)
            )
            if extra:
                reps[name, radius].append(
                    (np.nansum(val, axis=0), np.isfinite(val).sum(0))
                )
        for h in range(7):
            rows.append(
                dict(**meta, model=name, h=h, **{k: v[h] for k, v in rec.items()})
            )
        if extra:
            local(e, std, w, static, g, name, meta)


localrows = []


def local(e, std, w, static, g, name, meta):
    rng = np.random.default_rng(11)
    dist = cdist(g[:, :2], g[:, :2]) * 1000
    for h in (0, 6):
        a, b, u = np.where(np.isfinite(e[..., h]))
        pick = rng.choice(len(a), 3000, replace=False)
        a, b, u = a[pick], b[pick], u[pick]
        idx = dist[u].argsort(1)[:, :4]
        ix = (a[:, None], b[:, None], idx, h)
        err = e[ix]
        sd = std[ix]
        D = dist[idx[:, :, None], idx[:, None, :]]
        R = 0.95 * np.exp(-D / 100)
        if name == "P3diag":
            R *= 0
        if name in ("P2", "P4"):
            W = w[ix] if name == "P4" else np.broadcast_to(static[h], err.shape + (4,))
            R = (
                np.sqrt(W[:, :, None] * W[:, None]) * np.exp(-D[..., None] / ranges)
            ).sum(-1)
        R[:, np.arange(4), np.arange(4)] = 1
        L = np.linalg.cholesky(R * sd[:, :, None] * sd[:, None, :])
        z = np.linalg.solve(L, err[..., None])
        nll = (
            2 * np.log(2 * np.pi)
            + np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
            + 0.5 * (z * z).sum((1, 2))
        )
        sample = rng.normal(size=(len(a), 64, 4)) @ L.transpose(0, 2, 1)
        es = np.linalg.norm(sample - err[:, None], axis=2).mean(
            1
        ) - 0.5 * np.linalg.norm(sample[:, :32] - sample[:, 32:], axis=2).mean(1)
        localrows.append(
            dict(
                **meta,
                h=h,
                model=name,
                n=np.isfinite(nll).sum(),
                nll=np.nanmean(nll),
                energy=np.nanmean(es),
            )
        )


def bootstrap(reps):
    rng = np.random.default_rng(31)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    rows = []
    for radius in (10, 50):
        i, j, d = pairs(dg, radius)
        groups = np.unique(
            np.floor((dg[i, :2] + dg[j, :2]) * 5), axis=0, return_inverse=True
        )[1]
        n = groups.max() + 1
        sw = rng.multinomial(n, np.ones(n) / n, 1000)[:, groups]
        for name, ref in [
            ("P1", "P0"),
            ("P2", "P0"),
            ("P3fixed", "P1"),
            ("P3fixed", "P3diag"),
            ("P2", "P3fixed"),
            ("P4", "P3fixed"),
            ("P4", "P2"),
        ]:
            num = np.stack(
                [a[0] - b[0] for a, b in zip(reps[name, radius], reps[ref, radius])]
            )
            counts = np.stack([a[1] for a in reps[name, radius]])
            deltas = (num.sum((1, 2)) / counts.sum((1, 2))).mean(0)
            series = {}
            for key, weights, axis in [("time", tw, 2), ("space", sw, 1)]:
                den = weights @ counts.sum(axis)
                series[key] = (
                    (weights @ num.sum(axis)) / np.where(den, den, np.nan)
                ).mean(0)
            for h in [-1, *range(7)]:
                row = dict(
                    radius=radius,
                    model=name,
                    ref=ref,
                    h=h,
                    delta=deltas.mean() if h < 0 else deltas[h],
                )
                for key, sample in series.items():
                    q = sample.mean(1) if h < 0 else sample[:, h]
                    row[key + "_lo"], row[key + "_hi"] = np.nanquantile(
                        q, [0.025, 0.975]
                    )
                rows.append(row)
    pd.DataFrame(rows).to_csv(dest / "intervals.csv", index=False)


def crossvalidate():
    groups = np.unique(np.floor(cg[:, :2] * 10), axis=0, return_inverse=True)[1]
    folds = np.random.default_rng(1214).permutation(groups.max() + 1)[groups] % 5
    x = features(primary, False)
    records = []
    for seed in seeds:
        e = np.stack(
            [np.load(cache / f"cal_{seed}_{k}.npz")["errors"][0] for k in primary]
        )
        for f in range(5):
            m = folds != f
            model = fit(e[:, :, m], x[:, :, m], cg[m])
            const, bins, s, static, w = model(x[:, :, ~m])
            y = e[:, :, ~m]
            for radius in (10, 50):
                i, j, d = pairs(cg[~m], radius)
                z = y[:, :, i] - y[:, :, j]
                if not np.isfinite(z).any():
                    continue
                K = np.exp(-d[:, None] / ranges)
                fixed = 0.95 * np.exp(-d / 100)[None, None, :, None]
                for name, std, rho in [
                    ("P0", const, fixed),
                    ("P1", bins, fixed),
                    ("P3fixed", s, fixed),
                    ("P2", s, (K @ static.T)[None, None]),
                    (
                        "P4",
                        s,
                        (np.sqrt(w[:, :, i] * w[:, :, j]) * K[:, None, :]).sum(-1),
                    ),
                ]:
                    a, b = std[:, :, i], std[:, :, j]
                    val = crps(z, np.sqrt(a * a + b * b - 2 * a * b * rho))
                    records.append(
                        dict(
                            seed=seed,
                            fold=f,
                            radius=radius,
                            model=name,
                            pairs=np.isfinite(z).any((0, 1, 3)).sum(),
                            crps=np.nanmean(val),
                        )
                    )
            print("fold", seed, f, flush=True)
    pd.DataFrame(records).to_csv(dest / "cv.csv", index=False)


if __name__ == "__main__":
    from collections import defaultdict

    rows = []
    reps = defaultdict(list)
    with threadpool_limits(2):
        for seed in seeds:
            cal = np.stack(
                [np.load(cache / f"cal_{seed}_{k}.npz")["errors"][0] for k in primary]
            )
            model = fit(cal, features(primary, False), cg)
            print("fitted", seed, flush=True)
            ar = np.load(folder(seed) / "errors.npz")
            assert list(ar["layouts"]) == list(layouts) and np.array_equal(
                ar["origins"], td
            )
            for den in [0.2, 0.1, 0.4]:
                keys = [k for k in layouts if k.endswith(str(den))]
                e = ar["errors"][[list(layouts).index(k) for k in keys]].astype(float)
                evaluate(
                    e,
                    features(keys, True),
                    model,
                    dg,
                    dict(seed=seed, density=den),
                    rows,
                    reps,
                    den == 0.2,
                )
                print(seed, den, flush=True)
        bootstrap(reps)
        for file, records in [("metrics", rows), ("local", localrows)]:
            df = pd.DataFrame(records)
            assert np.isfinite(df.select_dtypes("number")).all().all()
            df.to_csv(dest / (file + ".csv"), index=False)
            print(
                df[df.density == 0.2]
                .groupby("model")
                .mean(numeric_only=True)
                .round(4)
                .to_string()
            )

        if "--skip-cv" not in __import__("sys").argv:
            crossvalidate()
