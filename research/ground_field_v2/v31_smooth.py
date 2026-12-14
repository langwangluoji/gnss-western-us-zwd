from research.ground_field_v2.v31_calibration import *
from scipy.spatial.distance import cdist
from scipy.special import ndtr
import sys

dest = out.with_name("20261214_smooth")
dest.mkdir(exist_ok=True)


def support():
    import torch
    from gnss_field.ground_field.v3 import (
        GraphDataset,
        StationGraphField,
        ForecastRequest,
    )
    from research.ground_field_v2.publication_baselines import (
        kriging_operator,
        trend_features,
    )

    torch.set_num_threads(2)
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
    nets = []
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
        )
        nets.append(net)
    kr = json.loads((base / "publication_package1/kriging.json").read_bytes())
    train = np.load(data / "train.npy", mmap_mode="r")
    with torch.inference_mode():
        for dev in (False, True):
            for key in layouts if dev else primary:
                tag = ("dev" if dev else "cal") + "_" + key
                rows = []
                for t in td if dev else tc:
                    c = np.array(layouts[key])
                    o, q, *_ = ds.batch(
                        int(t),
                        c,
                        np.arange(len(dg)) if dev else cal,
                        "dev" if dev else "calibration",
                        leads=(0,),
                    )
                    if dev:
                        q = ForecastRequest(
                            torch.tensor(cg[None], device="cuda"),
                            q.leads,
                            tuple(geo["train_ids"][cal].tolist()),
                            q.target_hours,
                        )
                    vals = train[t - hours[0], c, 0].astype(float)
                    valid = np.isfinite(vals)
                    s = geo["train"][c[valid]]
                    w, cov = kriging_operator(
                        s[:, :2] * 1000, cg[:, :2] * 1000, kr["selected"]
                    )
                    k = trend_features(cg, t) @ kr["beta"] + w @ (
                        vals[valid] - trend_features(s, t) @ kr["beta"]
                    )
                    dist = cdist(cg[:, :2], s[:, :2]) * 1000
                    x = [
                        np.log1p(dist.min(1) / 50),
                        np.abs(cg[:, 2] - s[dist.argmin(1), 2]) * 3,
                        np.sqrt(np.diag(cov) * kr["covariance_scale"]),
                    ]
                    for net in nets:
                        pred = (
                            net(o, q).mean[0, :, 0].cpu().numpy() * ds.std[0]
                            + ds.mean[0]
                        )
                        x.append(k - pred)
                    rows.append(np.stack(x, -1))
                np.save(cache / ("support_" + tag + ".npy"), rows)
                print(tag, flush=True)


if __name__ == "__main__" and "support" in sys.argv:
    with threadpool_limits(1):
        support()


def pairs(g, r):
    i, j = np.triu_indices(len(g), 1)
    d = np.linalg.norm(g[i, :2] - g[j, :2], axis=1) * 1000
    b = (d > 0) & (d < r)
    return i[b], j[b], d[b]


def scores(v, g):
    ans = {"h0": macro(v)}
    for r in [10, 50]:
        i, j, d = pairs(g, r)
        ans["p" + str(r)] = macro(v[..., i] - v[..., j])
    return ans


def smooth(g, s, rule, x, keep=None):
    d = cdist(g[:, :2], cg[:, :2]) * 1000
    delta = s[..., 3:].transpose(3, 0, 1, 2) * predict(rule, s[..., :3])
    out = {}
    for r in (15, 30, 60, 120):
        w = np.exp(-0.5 * (d / r) ** 2)
        if keep is not None:
            w[:, ~keep] = 0
        out[str(r)] = delta @ (w / np.maximum(1, w.sum(1, keepdims=True))).T
    # continuous interpolation, wider in sparse regions, narrower across relief
    a = np.clip(np.expm1(x[..., 0]) / 2, 0, 1)
    b = np.clip(x[..., 1], 0, 1)
    for name, t in [("distance", a), ("terrain", 1 - b), ("both", a * (1 - b))]:
        out[name] = (1 - t) * out["15"] + t * out["60"]
    return out


def loadset(dev, keys):
    tag = "dev" if dev else "cal"
    s = np.stack([np.load(cache / f"support_{tag}_{k}.npy") for k in keys])
    a = np.stack([np.load(cache / f"k_{tag}_{k}.npy") for k in keys])
    if dev:
        e = np.stack(
            [
                np.load(folder(seed) / "errors.npz")["errors"][
                    [list(layouts).index(k) for k in keys], :, :, 0
                ]
                for seed in seeds
            ]
        )
    else:
        e = np.stack(
            [
                [
                    np.load(cache / f"cal_{seed}_{k}.npz")["errors"][0, :, :, 0]
                    for k in keys
                ]
                for seed in seeds
            ]
        )
        assert np.nanmax(abs(s[..., 3:].transpose(3, 0, 1, 2) + e - a[..., 0])) < 0.001
    assert np.isfinite(s).all()
    return e.astype(float), a[..., 0], a[..., 1:], s


def crps(v, sd):
    z = v / sd
    return v * (2 * ndtr(z) - 1) + sd * (
        np.sqrt(2 / np.pi) * np.exp(-z * z / 2) - 1 / np.sqrt(np.pi)
    )


def intervals(variants, chosen, sigma, c, r):
    rng = np.random.default_rng(1214)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    rows = []

    def boot(x):
        valid = np.isfinite(x).astype(float)
        den = tw @ valid
        return np.nanmean(
            np.sqrt((tw @ np.nan_to_num(x**2)) / np.where(den, den, np.nan)), (0, 1, 3)
        )

    def record(n, metric, v):
        lo, hi = np.quantile(v, [0.025, 0.975])
        rows.append(dict(model=n, metric=metric, lo=lo, hi=hi))

    for n in chosen + ["Space", "E2"]:
        v = variants[n]
        record(n, "h0", boot(v) - boot(variants["Space"]))
        for radius in [10, 50]:
            i, j, d = pairs(dg, radius)
            sd = sigma * np.sqrt(2 * (1 - c * np.exp(-d / r)))
            err = v[..., i] - v[..., j]
            ref = variants["Space"][..., i] - variants["Space"][..., j]
            if radius == 10:
                record(n, "p10", boot(err) - boot(ref))
            for metric, delta in [
                ("joint-diag", crps(err, sd) - crps(err, sigma * np.sqrt(2))),
                ("joint-SpaceJoint", crps(err, sd) - crps(ref, sd)),
            ]:
                axes = (0, 1, 3)
                record(
                    n,
                    metric + str(radius),
                    (tw @ np.nansum(delta, axes)) / (tw @ np.isfinite(delta).sum(axes)),
                )
    pd.DataFrame(rows).to_csv(dest / "intervals.csv", index=False)


def main():
    from scipy.optimize import minimize

    e, k, x, s = loadset(False, primary)
    groups = np.unique(np.floor(cg[:, :2] * 10), axis=0, return_inverse=True)[1]
    fold = np.random.default_rng(1214).permutation(groups.max() + 1)[groups] % 5
    oof = {"Space": e}
    for f in range(5):
        m = fold != f
        mu = x[:, :, m].mean((0, 1, 2))
        sd = x[:, :, m].std((0, 1, 2))

        def loss(b):
            w = predict(dict(mu=mu, sd=sd, coef=b), x[:, :, m])
            return macro(e[..., m] + w * (k[..., m] - e[..., m])) + 0.1 * b[1:] @ b[1:]

        fit = minimize(
            loss,
            [0.2, 0, 0, 0],
            method="L-BFGS-B",
            bounds=[(0, 0.5)] + [(-0.5, 0.5)] * 3,
        )
        assert fit.success
        rule = dict(mu=mu, sd=sd, coef=fit.x)
        corrections = smooth(cg, s, rule, x)
        corrections.update(
            {"excluded_" + n: v for n, v in smooth(cg, s, rule, x, m).items()}
        )
        corrections["E2"] = predict(rule, x) * (k - e)
        for name, v in corrections.items():
            oof.setdefault(name, np.full_like(e, np.nan))[..., ~m] = (e + v)[..., ~m]
    cv = pd.DataFrame({n: scores(v, cg) for n, v in oof.items()}).T
    cv.to_csv(dest / "cv.csv")
    print(cv)
    # Select lowest h0 among non-degrading candidates, otherwise diagnostic h0 winner
    chosen = []
    for names in [["15", "30", "60", "120"], ["distance", "terrain", "both"]]:
        sub = cv.loc[names]
        ok = sub[
            (sub.p10 <= cv.loc["Space", "p10"]) & (sub.p50 <= cv.loc["Space", "p50"])
        ]
        chosen.append((ok if len(ok) else sub).h0.idxmin())
    i, j, d = pairs(cg, 50)
    sigma = float(np.sqrt(np.nanmean(e**2)))
    v = e[..., i] - e[..., j]
    grid = {
        (c, r): float(
            np.nanmean(crps(v, sigma * np.sqrt(2 * (1 - c * np.exp(-d / r)))))
        )
        for c in [0.7, 0.85, 0.95, 1.0]
        for r in [20, 50, 100, 200]
    }
    c, r = min(grid, key=grid.get)
    lock = dict(
        chosen=chosen,
        sigma=sigma,
        c=c,
        r=r,
        valid_pairs=int(np.isfinite(v).any((0, 1, 2)).sum()),
    )
    print(lock)
    (dest / "selection.json").write_text(json.dumps(lock, indent=2))
    rule = json.loads((out / "frozen.json").read_bytes())["E2"]
    b = json.loads((out / "constrained.json").read_bytes())["E2b"]
    rows = []
    prob = []
    regions = []
    for den in [0.1, 0.2, 0.4]:
        keys = [key for key in layouts if key.endswith(str(den))]
        e, k, x, s = loadset(True, keys)
        variants = dict(
            Space=e,
            E1=e + 0.1 * (k - e),
            E2=e + predict(rule, x) * (k - e),
            E2b=e + predict(b, x) * (k - e),
        )
        variants.update({n: e + v for n, v in smooth(dg, s, rule, x).items()})
        if den == 0.2:
            intervals(variants, chosen, sigma, c, r)
        for n, v in variants.items():
            for h, seed in enumerate(seeds):
                meta = dict(density=den, model=n, seed=seed)
                rows.append(dict(**meta, **scores(v[h], dg)))
                for label, mask in [
                    ("low", x[..., 1] < 0.3),
                    ("high", x[..., 1] >= 1),
                    ("near", x[..., 0] < np.log(2)),
                    ("far", x[..., 0] >= np.log(5)),
                ]:
                    z = v[h][mask]
                    regions.append(
                        dict(
                            **meta,
                            region=label,
                            count=np.isfinite(z).sum(),
                            rmse=np.sqrt(np.nanmean(z * z)),
                        )
                    )
                for radius in (10, 50):
                    i, j, d = pairs(dg, radius)
                    err = v[h, ..., i] - v[h, ..., j]
                    for mode, rho in [
                        ("diag", np.zeros_like(d)),
                        ("joint", c * np.exp(-d / r)),
                    ]:
                        sd = sigma * np.sqrt(2 * (1 - rho[:, None, None]))
                        prob.append(
                            dict(
                                **meta,
                                radius=radius,
                                mode=mode,
                                crps=np.nanmean(crps(err, sd)),
                                coverage=np.nanmean(
                                    np.where(
                                        np.isfinite(err),
                                        abs(err) <= 1.644854 * sd,
                                        np.nan,
                                    )
                                ),
                                width=np.nanmean(
                                    np.where(np.isfinite(err), 3.289708 * sd, np.nan)
                                ),
                                pairs=np.isfinite(err).any((1, 2)).sum(),
                            )
                        )
    for name, records in [("metrics", rows), ("prob", prob), ("regions", regions)]:
        df = pd.DataFrame(records)
        assert not df.isna().any().any()
        df.to_csv(dest / (name + ".csv"), index=False)
        if name == "metrics":
            print(df.groupby(["density", "model"]).mean())


if __name__ == "__main__" and "evaluate" in sys.argv:
    with threadpool_limits(1):
        main()
