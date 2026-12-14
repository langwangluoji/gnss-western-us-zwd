"""Run with 'large' to use 360 fit origins."""

from research.ground_field_v2.v31_expand import *
from collections import defaultdict

assert large
arms = {"GNSS": [0, 0], "T": [1, 0], "P": [0, 1], "TP": [1, 1]}


def meteo(ks, geom, clock):
    train = np.load(data / "train.npy", mmap_mode="r")
    rows = []
    for key in ks:
        c = np.array(layouts[key])
        assert set(c) <= set(split["fit"])
        t = clock[:, None] - hours[0]
        w = np.exp(-cdist(geo["train"][c, :2], geom[:, :2]) * 1000 / 75)

        def avg(v):
            den = np.isfinite(v).astype(float) @ w
            assert den.min() > 0
            return (np.nan_to_num(v) @ w) / den

        row = []
        for col in (1, 2):
            a = train[t, c, col].astype(float)
            d6 = a - train[t - 6, c, col]
            d24 = a - train[t - 24, c, col]
            row.extend([avg(a), avg(d6), avg(d24), np.sqrt(avg(d6**2))])
        rows.append(np.stack(row, -1))
    return np.stack(rows).astype("f")


def add(x, m, mask):
    return np.concatenate(
        [
            x,
            np.broadcast_to(
                (m * np.repeat(mask, 4).astype("f"))[..., None, :], x.shape[:-1] + (8,)
            ),
        ],
        -1,
    ).astype("f")


def ridge(x, e):
    # same penalized linear mean residual probe at each lead
    rules = []
    for h in range(7):
        valid = np.isfinite(e[..., h])
        a = x[..., h, :][valid].astype(float)
        mu = a.mean(0)
        sd = a.std(0).clip(0.001)
        z = (a - mu) / sd
        y = e[..., h][valid]
        rules.append(
            (
                mu,
                sd,
                y.mean(),
                np.linalg.solve(
                    z.T @ z + 0.01 * len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean())
                ),
            )
        )

    def predict(x):
        return np.stack(
            [
                bias + ((x[..., h, :] - mu) / sd) @ b
                for h, (mu, sd, bias, b) in enumerate(rules)
            ],
            -1,
        )

    return predict


def run_tp():
    raw = altitude(fit_inputs(), g).astype("f")
    m = meteo(keys, g, times)
    metrics = []
    events = []
    rep = defaultdict(list)
    for seed in seeds:
        ef = np.stack([np.load(cache / f"wide_{seed}_{key}.npy") for key in keys])
        for l, key in enumerate(keys):
            np.testing.assert_allclose(
                ef[l, :90], np.load(cache / f"fit_{seed}_{key}.npy"), atol=0.003
            )
        ec = np.stack([errors(seed, k, False) for k in primary])
        x, z, _ = inputs(primary, False, seed)
        old = fit(ec, x, cg)
        local = component(ec, altitude(np.concatenate([x, z], -1), cg), cg, "crps")
        models = {}
        reg = {}
        for name, mask in arms.items():
            a = add(raw, m, mask)
            reg[name] = ridge(a, ef)
            models[name] = component(ef, a, g, "nll")
            print(seed, name, flush=True)
        # Same architecture at both sample sizes
        models["small"] = component(
            ef[:, :90], add(raw[:, :90], m[:, :90], [0, 0]), g, "nll"
        )
        models["regional"] = component(ef, add(raw, m, [1, 1]), g, "nll", pressure=True)
        del a
        for den in [0.2, 0.1, 0.4]:
            ks = [k for k in layouts if k.endswith(str(den))]
            e = np.stack([errors(seed, k, True) for k in ks]).astype(float)
            x, z, _ = inputs(ks, True, seed)
            inp = altitude(np.concatenate([x, z], -1), dg)
            md = meteo(ks, dg, td)
            masks = {
                "all": np.ones(md.shape[:-1], bool),
                "cool24": md[..., 2] <= -6,
                "pressure6": abs(md[..., 5]) >= 4,
                "wetRise6": z[..., 0, 2] >= 10,
            }
            _, _, s, w, _ = old(x)
            i, j, d = pairs(dg, 50)
            k = np.exp(-d[:, None] / ranges)
            b, B = local(inp, i, j, k)
            for name in ["P2", *models]:
                corrected = e
                if name == "P2":
                    std, rho = s, k @ w.T
                else:
                    v = add(
                        inp,
                        md,
                        arms.get(name, [1, 1] if name == "regional" else [0, 0]),
                    )
                    a, A = models[name](v, i, j, k)
                    std = np.sqrt(0.5 * (a * a + b * b))
                    rho = (
                        0.5
                        * (a[:, :, i] * a[:, :, j] * A + b[:, :, i] * b[:, :, j] * B)
                        / (std[:, :, i] * std[:, :, j])
                    )
                    if name in reg:
                        corrected = e - reg[name](v)
                vals = {}
                for r in [0, 10, 50]:
                    if r:
                        mask = d < r
                        u, v = i[mask], j[mask]
                        err = e[:, :, u] - e[:, :, v]
                        su, sv = std[:, :, u], std[:, :, v]
                        scale = np.sqrt(
                            su * su
                            + sv * sv
                            - 2
                            * su
                            * sv
                            * (rho[mask] if rho.ndim == 2 else rho[:, :, mask])
                        )
                    else:
                        err, scale = e, std
                    val = crps(err, scale)
                    vals[f"p{r}"] = np.nanmean(val, (0, 1, 2))
                    vals[f"c{r}"] = np.nanmean(
                        np.where(
                            np.isfinite(err), abs(err) <= 1.644854 * scale, np.nan
                        ),
                        (0, 1, 2),
                    )
                    if den == 0.2:
                        rep[name, r].append(
                            (np.nansum(val, axis=0), np.isfinite(val).sum(0))
                        )
                        if r == 0 and name not in ("small", "regional"):
                            for label, flag in masks.items():
                                for h in (0, 6):
                                    keep = flag & np.isfinite(e[..., h])
                                    if keep.any():
                                        events.append(
                                            dict(
                                                seed=seed,
                                                model=name,
                                                event=label,
                                                h=h,
                                                n=keep.sum(),
                                                origins=keep.any((0, 2)).sum(),
                                                single=val[..., h][keep].mean(),
                                                ridge_rmse=np.sqrt(
                                                    np.mean(
                                                        corrected[..., h][keep] ** 2
                                                    )
                                                ),
                                            )
                                        )
                for lead in range(7):
                    metrics.append(
                        dict(
                            seed=seed,
                            model=name,
                            density=den,
                            h=lead,
                            **{k: v[lead] for k, v in vals.items()},
                        )
                    )
            print(seed, den, flush=True)
        pd.DataFrame(metrics).to_csv(dest / "meteo.csv", index=False)
        pd.DataFrame(events).to_csv(dest / "events.csv", index=False)
    bootstrap(
        rep,
        [
            ("GNSS", "small"),
            ("GNSS", "P2"),
            ("T", "GNSS"),
            ("P", "GNSS"),
            ("TP", "GNSS"),
            ("regional", "GNSS"),
            ("regional", "T"),
            ("regional", "TP"),
            ("TP", "T"),
            ("TP", "P2"),
        ],
        "meteo_ci.csv",
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        run_tp()
