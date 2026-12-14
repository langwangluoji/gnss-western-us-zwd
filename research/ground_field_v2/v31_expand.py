"""Data scaling probe with masked fit queries."""

from research.ground_field_v2.v31_signal import *
from research.ground_field_v2.v31_calibration import macro

keys = list(layouts)[:3]
groups = geo["train_groups"]
qidx = np.array(
    [i for i in split["fit"] if groups[i] not in set(groups[layouts[keys[-1]]])]
)
qidx = qidx[np.unique(groups[qidx], return_index=True)[1]]
g = geo["train"][qidx]
assert all(not set(groups[qidx]).intersection(groups[layouts[k]]) for k in keys)
times = tc[::2]
large = "large" in sys.argv
tag = "wide" if large else "fit"
if large:
    pool = np.setdiff1d(np.arange(tc[0], tc[-1] + 1), tc)
    times = np.r_[times, np.random.default_rng(312).choice(pool, 270, replace=False)]


@torch.inference_mode()
def probe():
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
    print(len(qidx), len(pairs(g, 10)[0]), flush=True)
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
        )
        for k in keys:
            fn = cache / f"{tag}_{seed}_{k}.npy"
            if fn.exists():
                continue
            rows = []
            for t in times:
                o, q, y, m = ds.batch(int(t), layouts[k], qidx, "train")
                p = net(o, q)
                rows.append(
                    ((p.mean - y) * ds.std[0])
                    .masked_fill(~m, float("nan"))[0]
                    .cpu()
                    .numpy()
                )
            np.save(fn, rows)
            print(fn.name, flush=True)


if __name__ == "__main__" and "probe" in sys.argv:
    probe()


def fit_inputs():
    train = np.load(data / "train.npy", mmap_mode="r")
    rows = []
    for k in keys:
        c = np.array(layouts[k])
        d = cdist(g[:, :2], geo["train"][c, :2]) * 1000
        w = np.exp(-d / 75).T

        def avg(v):
            return (np.nan_to_num(v) @ w) / np.maximum(
                np.isfinite(v).astype(float) @ w, 1e-9
            )

        t = times[:, None] - hours[0]
        now = train[t, c, 0].astype(float)
        diff = now - train[t - 6, c, 0]
        masked = np.where(np.isfinite(now)[:, None, :], d, np.inf)
        nearest = masked.argmin(-1)
        a = np.stack(
            [
                np.log1p(masked.min(-1) / 50),
                abs(g[:, 2] - geo["train"][c[nearest], 2]) * 3,
                avg(now),
                np.sqrt(np.maximum(avg(now**2) - avg(now) ** 2, 0)),
                avg(diff),
                np.sqrt(avg(diff**2)),
            ],
            -1,
        )
        rows.append(a)
    a = np.stack(rows)
    z = np.broadcast_to(a[..., None, :], a.shape[:-1] + (7, 6))
    return np.concatenate(
        [
            z[..., :2],
            np.broadcast_to(np.arange(7) / 6, z.shape[:-1])[..., None],
            z[..., 2:],
        ],
        -1,
    )


def altitude(z, geom):
    return np.concatenate(
        [z, np.broadcast_to(3 * geom[:, 2, None], z.shape[:-1])[..., None]], -1
    )


def scale_trial():
    from collections import defaultdict

    rep = defaultdict(list)
    records = []
    raw = fit_inputs()
    assert np.isfinite(raw).all()
    for seed in seeds:
        efit = np.stack([np.load(cache / f"{tag}_{seed}_{key}.npy") for key in keys])
        ecal = np.stack([errors(seed, k, False) for k in primary])
        x, z, _ = inputs(primary, False, seed)
        old = fit(ecal, x, cg)
        cz = np.concatenate([x, z], -1)
        models = {
            "cal": component(ecal, cz, cg, "nll"),
            "short": component(efit[:, ::4], raw[:, ::4], g, "nll"),
            "expanded": component(efit, raw, g, "nll"),
            "height": component(efit, altitude(raw, g), g, "nll"),
        }
        models["vertical"] = component(efit, altitude(raw, g), g, "nll", True)
        models["local"] = component(ecal, altitude(cz, cg), cg, "crps")
        models["vlocal"] = component(ecal, altitude(cz, cg), cg, "crps", True)
        for den in [0.2, 0.1, 0.4]:
            ks = [k for k in layouts if k.endswith(str(den))]
            e = np.stack([errors(seed, k, True) for k in ks]).astype(float)
            x, z, _ = inputs(ks, True, seed)
            inp = np.concatenate([x, z], -1)
            _, _, s, w, _ = old(x)
            i, j, d = pairs(dg, 50)
            k = np.exp(-d[:, None] / ranges)
            stored = {}
            for name in ["P2", *models, "blend", "vblend"]:
                if name == "P2":
                    std, rho = s, k @ w.T
                elif name in ("blend", "vblend"):
                    a, A = stored["height" if name == "blend" else "vertical"]
                    b, B = stored["local" if name == "blend" else "vlocal"]
                    std = np.sqrt(0.5 * (a * a + b * b))
                    rho = (
                        0.5
                        * (a[:, :, i] * a[:, :, j] * A + b[:, :, i] * b[:, :, j] * B)
                        / (std[:, :, i] * std[:, :, j])
                    )
                else:
                    std, rho = models[name](
                        (
                            altitude(inp, dg)
                            if name in ("height", "vertical", "local", "vlocal")
                            else inp
                        ),
                        i,
                        j,
                        k,
                    )
                if name in ("height", "vertical", "local", "vlocal"):
                    stored[name] = (std, rho)
                vals = {}
                for radius in [0, 10, 50]:
                    if radius:
                        mask = d < radius
                        a, b = i[mask], j[mask]
                        err = e[:, :, a] - e[:, :, b]
                        u, v = std[:, :, a], std[:, :, b]
                        scale = np.sqrt(
                            u * u
                            + v * v
                            - 2
                            * u
                            * v
                            * (rho[mask] if rho.ndim == 2 else rho[:, :, mask])
                        )
                    else:
                        err, scale = e, std
                    val = crps(err, scale)
                    vals[f"p{radius}"] = np.nanmean(val, (0, 1, 2))
                    vals[f"c{radius}"] = np.nanmean(
                        np.where(
                            np.isfinite(err), abs(err) <= 1.644854 * scale, np.nan
                        ),
                        (0, 1, 2),
                    )
                    if den == 0.2:
                        rep[name, radius].append(
                            (np.nansum(val, axis=0), np.isfinite(val).sum(0))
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
    assert np.isfinite(df.select_dtypes("number")).all().all()
    print(df.groupby(["density", "model"]).mean().round(5).to_string())
    df.to_csv(dest / "scale.csv", index=False)
    bootstrap(
        rep,
        [
            ("expanded", "short"),
            ("height", "expanded"),
            ("expanded", "cal"),
            ("height", "P2"),
            ("expanded", "P2"),
            ("vertical", "height"),
            ("vertical", "P2"),
            ("local", "P2"),
            ("vlocal", "P2"),
            ("blend", "P2"),
            ("vblend", "P2"),
            ("vblend", "blend"),
        ],
        "scale_ci.csv",
    )


if __name__ == "__main__" and "compare" in sys.argv:
    with threadpool_limits(2):
        scale_trial()
