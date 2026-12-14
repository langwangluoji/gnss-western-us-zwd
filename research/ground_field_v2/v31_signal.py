"""Screen frozen GNSS features; run extract then screen."""

from research.ground_field_v2.v31_heads import (
    features,
    fit,
    pairs,
    crps,
    ranges,
    torch,
    nn,
    cdist,
)
from research.ground_field_v2.v31_calibration import (
    np,
    pd,
    cache,
    out,
    folder,
    layouts,
    primary,
    seeds,
    cg,
    dg,
    td,
    tc,
    hours,
    geo,
    data,
    split,
    cal,
    cfg,
    threadpool_limits,
)
import sys

dest = out.with_name("20261214_signal")
dest.mkdir(exist_ok=True)


def errors(seed, key, dev):
    if dev:
        return np.load(folder(seed) / "errors.npz")["errors"][list(layouts).index(key)]
    return np.load(cache / f"cal_{seed}_{key}.npz")["errors"][0]


@torch.inference_mode()
def extract(keys):
    from gnss_field.ground_field.v3 import GraphDataset, StationGraphField

    a = cfg["normalization"]
    ds = GraphDataset(
        data,
        split["fit"],
        a["mean"][:1],
        a["std"][:1],
        device="cuda",
        calibration=cal,
        paired_layout=True,
    )
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
        )
        for key in keys:
            for dev in ([False, True] if key in primary else [True]):
                fn = cache / f"hid_{seed}_{key}_{int(dev)}.npy"
                if fn.exists():
                    continue
                ref = errors(seed, key, dev)
                hidden = []
                for ix, t in enumerate(td if dev else tc):
                    o, q, y, m = ds.batch(
                        int(t),
                        layouts[key],
                        np.arange(len(dg)) if dev else cal,
                        "dev" if dev else "calibration",
                    )
                    p = net(o, q)
                    err = (
                        ((p.mean - y) * ds.std[0])
                        .masked_fill(~m, float("nan"))[0]
                        .cpu()
                        .numpy()
                    )
                    np.testing.assert_allclose(err, ref[ix], atol=0.003)
                    hidden.append(
                        p.features.reshape(*err.shape, -1).half().cpu().numpy()
                    )
                np.save(fn, np.stack(hidden))
                print(fn.name, flush=True)


if __name__ == "__main__" and "extract" in sys.argv:
    extract(list(layouts) if "all" in sys.argv else primary)


def inputs(keys, dev, seed):
    x = features(keys, dev)
    times = (td if dev else tc) - hours[0]
    train = np.load(data / "train.npy", mmap_mode="r")
    g = dg if dev else cg
    summaries = []
    for key in keys:
        c = np.array(layouts[key])
        assert set(c) <= set(split["fit"])
        d = cdist(g[:, :2], geo["train"][c, :2]) * 1000
        w = np.exp(-d / 75).T

        def avg(v):
            return (np.nan_to_num(v) @ w) / np.maximum(
                np.isfinite(v).astype(float) @ w, 1e-9
            )

        now = train[times[:, None], c, 0].astype(float)
        diff = now - train[times[:, None] - 6, c, 0]
        summaries.append(
            np.stack(
                [
                    avg(now),
                    np.sqrt(np.maximum(avg(now**2) - avg(now) ** 2, 0)),
                    avg(diff),
                    np.sqrt(avg(diff**2)),
                ],
                -1,
            )
        )
    z = np.stack(summaries)
    z = np.broadcast_to(z[..., None, :], x.shape[:-1] + (4,))
    h = np.stack([np.load(cache / f"hid_{seed}_{key}_{int(dev)}.npy") for key in keys])
    return x, z, h


def scale_model(e, raw):
    # bounded log-scale network, conditional Gaussian likelihood
    torch.manual_seed(311)
    rng = np.random.default_rng(311)
    valid = np.flatnonzero(np.isfinite(e))
    X = raw.reshape(e.size, -1).astype("f")
    sub = X[rng.choice(valid, 30000)].astype(float)
    mu = sub.mean(0).astype("f")
    sd = sub.std(0).clip(0.001).astype("f")

    def transform(a):
        return torch.from_numpy(((a.astype("f") - mu) / sd).clip(-5, 5))

    x = transform(X)
    y = torch.tensor(e.flatten(), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    def pred(x):
        return 2 + 10 * nn.functional.softplus(net(x).squeeze(-1))

    for step in range(500):
        ix = rng.choice(valid, 2048)
        s = pred(x[ix])
        loss = (s.log() + 0.5 * (y[ix] / s) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict_scale(a):
        return np.concatenate(
            [
                pred(transform(v)).numpy()
                for v in a.reshape(-1, len(mu)).reshape(len(a), -1, len(mu))
            ]
        ).reshape(a.shape[:-1])

    return predict_scale


def balanced(e, s):
    i, j, d = pairs(cg, 50)
    _, grp = np.unique(
        np.floor((cg[i, :2] + cg[j, :2]) * 5), axis=0, return_inverse=True
    )
    z = e[:, :, i] - e[:, :, j]
    idx = np.flatnonzero(np.isfinite(z))
    labels = grp[np.unravel_index(idx, z.shape)[2]]
    groups = [idx[labels == k] for k in np.unique(labels)]
    rng = np.random.default_rng(310)
    logits = nn.Parameter(torch.zeros(7, 5))
    opt = torch.optim.Adam([logits], lr=0.015)
    K = torch.tensor(np.exp(-d[:, None] / ranges), dtype=torch.float32)
    for step in range(500):
        ix = np.concatenate(
            [rng.choice(v, max(1, 4096 // len(groups))) for v in groups]
        )
        a, b, p, h = np.unravel_index(ix, z.shape)
        u, v = torch.tensor(s[a, b, i[p], h]), torch.tensor(s[a, b, j[p], h])
        corr = (logits.softmax(-1)[h, :4] * K[p]).sum(1)
        var = u * u + v * v - 2 * u * v * corr
        loss = (var.log() + torch.tensor(z[a, b, p, h] ** 2) / var).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return logits.detach().softmax(-1).numpy()[:, :4]


def component(e, raw, g, objective, vertical=False, pressure=False):
    # Conditional amplitudes of four shared spatial processes and independent noise
    torch.manual_seed(314)
    rng = np.random.default_rng(314)
    X = raw.reshape(e.size, -1).astype("f")
    valid = np.flatnonzero(np.isfinite(e))
    sub = X[rng.choice(valid, 30000)].astype(float)
    mu = sub.mean(0).astype("f")
    sd = sub.std(0).clip(0.001).astype("f")

    def transform(a):
        return torch.from_numpy(((a.astype("f") - mu) / sd).clip(-5, 5))

    x = transform(X)
    y = torch.tensor(e.flatten(), dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(X.shape[-1], 24), nn.SiLU(), nn.Linear(24, 5 + int(vertical))
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)

    def amp(a):
        z = net(a)
        if pressure:
            local = net(torch.cat([a[..., :-4], torch.zeros_like(a[..., -4:])], -1))
            z = torch.cat([local[..., :3], z[..., 3:4], local[..., 4:]], -1)
        return 0.25 + nn.functional.softplus(z) * 6

    i, j, d = pairs(g, 50)
    diff = e[:, :, i] - e[:, :, j]
    good = np.flatnonzero(np.isfinite(diff))
    idx = np.arange(e.size).reshape(e.shape)
    K = torch.tensor(np.exp(-d[:, None] / ranges), dtype=torch.float32)

    def loss(err, var):
        if objective == "nll":
            return 0.5 * (var.log() + err.square() / var).mean()
        scale = var.sqrt()
        z = err / scale
        return (
            err * torch.erf(z / np.sqrt(2))
            + scale
            * (np.sqrt(2 / np.pi) * torch.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi))
        ).mean()

    if vertical:
        K = torch.cat(
            [
                K,
                torch.tensor(
                    np.exp(-d / 100 - abs(g[i, 2] - g[j, 2]) * 6), dtype=torch.float32
                )[:, None],
            ],
            1,
        )
    for step in range(650):
        ix = rng.choice(valid, 2048)
        a, b, p, h = np.unravel_index(rng.choice(good, 2048), diff.shape)
        u, v = amp(x[idx[a, b, i[p], h]]), amp(x[idx[a, b, j[p], h]])
        var = (u * u + v * v).sum(-1) - 2 * (u[:, :-1] * v[:, :-1] * K[p]).sum(-1)
        l = loss(y[ix], amp(x[ix]).square().sum(-1)) + loss(
            torch.tensor(diff[a, b, p, h]), var.clamp_min(0.01)
        )
        opt.zero_grad()
        l.backward()
        opt.step()

    @torch.no_grad()
    def apply(raw, i, j, K):
        A = amp(transform(raw)).numpy()
        std = np.linalg.norm(A, axis=-1)
        B = A[..., :-1] / std[..., None]
        if vertical:
            K = np.column_stack(
                [
                    K,
                    np.exp(
                        -np.linalg.norm(dg[i, :2] - dg[j, :2], axis=1) * 10
                        - abs(dg[i, 2] - dg[j, 2]) * 6
                    ),
                ]
            )
        rho = (B[:, :, i] * B[:, :, j] * K[:, None]).sum(-1)
        return std, rho

    return apply


def screen(dens):
    from collections import defaultdict

    records = []
    weights = []
    rep = defaultdict(list)
    for seed in seeds:
        e = np.stack([errors(seed, k, False) for k in primary])
        x, z, h = inputs(primary, False, seed)
        old = fit(e, x, cg)
        _, _, s, w, _ = old(x)
        bal = balanced(e, s)
        for name, mat in [("P2", w), ("balanced", bal)]:
            for lead, row in enumerate(mat):
                weights.append(
                    dict(
                        seed=seed,
                        model=name,
                        h=lead,
                        **{f"w{r}": v for r, v in zip(ranges, row)},
                        noise=1 - row.sum(),
                        rho10=row @ np.exp(-10 / ranges),
                        rho50=row @ np.exp(-50 / ranges),
                    )
                )
        models = {
            name: scale_model(e, np.concatenate([x, v], -1))
            for name, v in [("geometry", x[..., :0]), ("weather", z), ("hidden", h)]
        }
        comps = {
            obj: component(e, np.concatenate([x, z], -1), cg, obj)
            for obj in ("nll", "crps")
        }
        del h
        for den in dens:
            keys = [k for k in layouts if k.endswith(str(den))]
            e = np.stack([errors(seed, k, True) for k in keys]).astype(float)
            x, z, h = inputs(keys, True, seed)
            _, _, s, _, _ = old(x)
            i, j, d = pairs(dg, 50)
            k = np.exp(-d[:, None] / ranges)
            R = k @ w.T
            f = 0.95 * np.exp(-d[:, None] / 100)
            taper = np.arange(7) / 6
            cases = {
                "P2": (s, R),
                "ramp": (s, f * (1 - taper) + R * taper),
                "balanced": (s, k @ bal.T),
            }
            for name, v in [("geometry", x[..., :0]), ("weather", z), ("hidden", h)]:
                cases[name] = (models[name](np.concatenate([x, v], -1)), R)
            for obj, model in comps.items():
                cases[obj] = model(np.concatenate([x, z], -1), i, j, k)
            del h, v
            for name, (std, rho) in cases.items():
                assert np.isfinite(std).all()
                single = crps(e, std)
                vals = dict(
                    single=np.nanmean(single, (0, 1, 2)),
                    cov=np.nanmean(
                        np.where(np.isfinite(e), abs(e) <= 1.644854 * std, np.nan),
                        (0, 1, 2),
                    ),
                )

                def save(radius, val):
                    if den == 0.2:
                        rep[name, radius].append(
                            (np.nansum(val, axis=0), np.isfinite(val).sum(0))
                        )

                save(0, single)
                for rad in [10, 50]:
                    mask = d < rad
                    a, b = i[mask], j[mask]
                    err = e[:, :, a] - e[:, :, b]
                    u, v = std[:, :, a], std[:, :, b]
                    scale = np.sqrt(
                        u * u
                        + v * v
                        - 2 * u * v * (rho[mask] if rho.ndim == 2 else rho[:, :, mask])
                    )
                    val = crps(err, scale)
                    save(rad, val)
                    vals[f"p{rad}"] = np.nanmean(val, (0, 1, 2))
                    vals[f"c{rad}"] = np.nanmean(
                        np.where(
                            np.isfinite(err), abs(err) <= 1.644854 * scale, np.nan
                        ),
                        (0, 1, 2),
                    )
                for lead in range(7):
                    records.append(
                        dict(
                            seed=seed,
                            model=name,
                            density=den,
                            h=lead,
                            **{k: v[lead] for k, v in vals.items()},
                        )
                    )
            print(seed, den, flush=True)
    df = pd.DataFrame(records)
    print(df.groupby(["density", "model"]).mean().round(5).to_string())
    pd.DataFrame(weights).to_csv(dest / "kernels.csv", index=False)
    df.to_csv(dest / "scores.csv", index=False)
    bootstrap(rep)


def bootstrap(reps, comparisons=None, file="intervals.csv"):
    rng = np.random.default_rng(31)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    rows = []
    for radius in (0, 10, 50):
        i, j, d = pairs(dg, radius)
        groups = np.unique(
            np.floor((dg[i, :2] + dg[j, :2]) * 5), axis=0, return_inverse=True
        )[1]
        if radius == 0:
            groups = np.unique(np.floor(dg[:, :2] * 10), axis=0, return_inverse=True)[1]
        n = groups.max() + 1
        sw = rng.multinomial(n, np.ones(n) / n, 1000)[:, groups]
        for name, ref in comparisons or [
            (m, "P2")
            for m in (
                "nll",
                "crps",
                "geometry",
                "balanced",
                "ramp",
                "weather",
                "hidden",
            )
        ] + [("hidden", "weather"), ("weather", "geometry")]:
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
    pd.DataFrame(rows).to_csv(dest / file, index=False)


if __name__ == "__main__" and "screen" in sys.argv:
    with threadpool_limits(2):
        screen([0.2, 0.1, 0.4] if "all" in sys.argv else [0.2])
