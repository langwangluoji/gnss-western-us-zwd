"""Frozen Space calibration and final-query diagnostics. Run with PYTHONPATH=src;."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

base = Path("artifacts/ground_field_v2")
run = base / "tongji_v3/formal_01"
cache = base / "v31_calibration"
out = Path("experiments/us/20261214_calibration")
for d in (cache, out):
    d.mkdir(exist_ok=True)
data = base / "data_v1"
cfg = json.loads((run / "contract.json").read_bytes())
split = cfg["split"]
cal = np.array(split["calibration"])
layouts = split["layouts"]
primary = [k for k in layouts if k.endswith("_0.2")]
hours = np.load(data / "hours.npy")
cut = int(np.datetime64("2019-01-01", "h").astype(int))
tc = np.linspace(hours[0] + 719, cut - 7, 180, dtype=int)
td = np.array(cfg["origins"])
geo = np.load(data / "geometry.npz")
cg = geo["train"][cal]
dg = geo["dev"]
seeds = (17, 42)
assert len(cal) == 120 and max(tc) + 6 < cut and min(td) >= cut


def folder(seed):
    return run / f"checkpoints/space_off_mean_{seed}"


def model_pass(dev):
    import torch
    from gnss_field.ground_field.v3 import GraphDataset, StationGraphField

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
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(folder(seed) / "best.pt", map_location="cpu", weights_only=True)
        )
        if dev:
            frozen = json.loads((out / "frozen.json").read_bytes())
            avg = torch.tensor(
                frozen["gates"][str(seed)], device="cuda", dtype=torch.float32
            )[None, :, None, :]
            capture = []
            net.read.register_forward_pre_hook(
                lambda m, args: capture.append(args) if args[-1] == "adaptive" else None
            )
            ar = np.load(folder(seed) / "errors.npz")
            assert list(ar["layouts"]) == list(layouts) and np.array_equal(
                ar["origins"], td
            )
            ref = ar["errors"]
        for key in primary:
            fn = cache / f"{'dev' if dev else 'cal'}_{seed}_{key}.npz"
            errors = []
            gates = []
            with torch.inference_mode():
                for t in td if dev else tc:
                    o, q, y, m = ds.batch(
                        int(t),
                        layouts[key],
                        np.arange(len(dg)) if dev else cal,
                        "dev" if dev else "calibration",
                    )
                    p, diag = net(o, q, diagnostics=True)

                    def err(mu):
                        return ((mu - y) * ds.std[0]).masked_fill(~m, float("nan"))[0]

                    row = [err(p.mean)]
                    if dev:
                        query, nodes, hood, _ = capture.pop()
                        b = [
                            net.read(query, nodes, hood, k)[0]
                            for k in ("8", "32", "96")
                        ]
                        for r in (avg.mean(1, keepdim=True), avg):
                            z = (
                                b[2]
                                + r[..., 0:1] * (b[1] - b[2])
                                + r[..., 1:2] * (b[0] - b[1])
                            )
                            row.append(
                                err(
                                    net.mu(net.head(query + z))
                                    .squeeze(-1)
                                    .transpose(1, 2)
                                )
                            )
                    gates.append(diag["space"][0].mean(1).cpu().numpy())
                    errors.append(torch.stack(row).cpu().numpy())
            errors = np.stack(errors, 1)
            if dev:
                np.testing.assert_allclose(
                    errors[0], ref[list(layouts).index(key)], atol=0.001
                )
            np.savez(fn, errors=errors, gates=gates)
            print(fn.name, flush=True)


def kriging(dev):
    from research.ground_field_v2.publication_baselines import (
        kriging_operator,
        trend_features,
    )

    kr = json.loads((base / "publication_package1/kriging.json").read_bytes())
    train = np.load(data / "train.npy", mmap_mode="r")
    query = np.load(data / "dev.npy", mmap_mode="r") if dev else train
    idx = np.arange(len(dg)) if dev else cal
    g = dg if dev else cg
    for key in layouts if dev else primary:
        rows = []
        c = np.array(layouts[key])
        for t in td if dev else tc:
            pos = int(t - hours[0])
            vals = train[pos, c, 0].astype(float)
            valid = np.isfinite(vals)
            s = geo["train"][c[valid]]
            assert len(s)
            w, cov = kriging_operator(s[:, :2] * 1000, g[:, :2] * 1000, kr["selected"])
            k = trend_features(g, t) @ kr["beta"] + w @ (
                vals[valid] - trend_features(s, t) @ kr["beta"]
            )
            dist = np.linalg.norm(g[:, None, :2] - s[None, :, :2], axis=-1) * 1000
            nearest = dist.argmin(1)
            rows.append(
                np.stack(
                    [
                        k - query[pos, idx, 0],
                        np.log1p(dist.min(1) / 50),
                        np.abs(g[:, 2] - s[nearest, 2]) * 3,
                        np.sqrt(np.diag(cov) * kr["covariance_scale"]),
                    ],
                    -1,
                )
            )
        rows = np.stack(rows)
        if dev:
            np.testing.assert_allclose(
                rows[:, :, 0],
                np.load(base / f"spatial_v3_2019/{key}.npz")["kriging_h"][:, :, 0],
                atol=0.001,
            )
        np.save(cache / f"k_{'dev' if dev else 'cal'}_{key}.npy", rows)
        print(key, flush=True)


def macro(e):
    n = np.isfinite(e).sum(-2)
    return np.nanmean(np.sqrt(np.nansum(e**2, -2) / np.where(n, n, np.nan)))


def predict(rule, x):
    z = np.clip((x - rule["mu"]) / rule["sd"], -4, 4)
    return np.clip(rule["coef"][0] + z @ rule["coef"][1:], 0, 0.5)


def fit():
    from scipy.optimize import minimize

    arr = np.stack([np.load(cache / f"k_cal_{k}.npy") for k in primary])
    e = np.stack(
        [
            [np.load(cache / f"cal_{s}_{k}.npz")["errors"][0, :, :, 0] for k in primary]
            for s in seeds
        ]
    ).astype(float)
    x = arr[..., 1:]
    k = arr[..., 0]
    assert np.array_equal(np.isfinite(e), np.broadcast_to(np.isfinite(k), e.shape))
    groups = np.unique(np.floor(cg[:, :2] * 10), axis=0, return_inverse=True)[1]
    fold = np.random.default_rng(1214).permutation(groups.max() + 1)[groups] % 5
    rows = []
    for i in [0, 1, 2, 3, 4, -1]:
        mask = fold != i
        hold = ~mask if i != -1 else mask
        ee = e[..., mask]
        diff = k[..., mask] - ee
        fixed = {w: macro(ee + w * diff) for w in [0.0, 0.1, 0.25, 0.5]}
        w = min(fixed, key=fixed.get)
        mu = x[:, :, mask].mean((0, 1, 2))
        sd = x[:, :, mask].std((0, 1, 2))
        rule = dict(mu=mu.tolist(), sd=sd.tolist())
        z = np.clip((x[:, :, mask] - mu) / sd, -4, 4)

        def loss(b):
            a = np.clip(b[0] + z @ b[1:], 0, 0.5)
            return macro(ee + diff * a) + 0.1 * (b[1:] @ b[1:])

        opt = minimize(
            loss,
            [0.2, 0, 0, 0],
            method="L-BFGS-B",
            bounds=[(0, 0.5)] + [(-0.5, 0.5)] * 3,
        )
        assert opt.success, opt.message
        rule["coef"] = opt.x.tolist()
        a = predict(rule, x[:, :, hold])
        test = e[..., hold]
        delta = k[..., hold] - test
        rows.append(
            dict(
                fold=i,
                valid_sites=int(np.isfinite(test).any((0, 1, 2)).sum()),
                w=w,
                space=macro(test),
                E1=macro(test + w * delta),
                E2=macro(test + a * delta),
            )
        )
    frozen = dict(
        E1=w,
        E2=rule,
        cal_scores=fixed,
        groups=int(groups.max() + 1),
        gates={
            s: np.mean(
                [np.load(cache / f"cal_{s}_{key}.npz")["gates"] for key in primary],
                axis=(0, 1),
            ).tolist()
            for s in seeds
        },
    )
    pd.DataFrame(rows).to_csv(out / "cv.csv", index=False)
    (out / "frozen.json").write_text(json.dumps(frozen, indent=2, allow_nan=False))
    print(rows, flush=True)


def evaluate():
    constrained_rule = json.loads((out / "constrained.json").read_bytes())["E2b"]
    from collections import defaultdict

    frozen = json.loads((out / "frozen.json").read_bytes())
    i, j = np.triu_indices(len(dg), 1)
    km = np.linalg.norm(dg[i, :2] - dg[j, :2], axis=1) * 1000
    rows = []
    regional = []
    gate = []
    reps = defaultdict(list)
    rng = np.random.default_rng(1214)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    _, group = np.unique(np.floor(dg[:, :2] * 10), axis=0, return_inverse=True)
    ng = group.max() + 1
    sw = rng.multinomial(ng, np.ones(ng) / ng, 1000)[:, group].astype(float)

    def boot(x, sw=sw):
        valid = np.isfinite(x).astype(float)
        den = tw @ valid
        temporal = np.nanmean(
            np.sqrt(tw @ np.nan_to_num(x**2) / np.where(den, den, np.nan)), 1
        )
        n = valid.sum(0)
        rmse = np.sqrt(np.nansum(x**2, 0) / np.where(n, n, np.nan))
        spatial = (sw @ np.nan_to_num(rmse)) / (sw @ np.isfinite(rmse).astype(float))
        return np.stack([temporal, spatial])

    pair_sw = {}
    for r in (10, 50):
        m = (km > 0) & (km < r)
        mid = (dg[i[m], :2] + dg[j[m], :2]) / 2
        gr = np.unique(np.floor(mid * 10), axis=0, return_inverse=True)[1]
        n = gr.max() + 1
        pair_sw[r] = rng.multinomial(n, np.ones(n) / n, 1000)[:, gr].astype(float)
    for seed in seeds:
        ref = np.load(folder(seed) / "errors.npz")["errors"].astype(float)
        for l, key in enumerate(layouts):
            arr = np.load(cache / f"k_dev_{key}.npy")
            k = arr[..., 0]
            x = arr[..., 1:]
            a = predict(frozen["E2"], x)
            e = ref[l, :, :, 0]
            assert np.array_equal(np.isfinite(k), np.isfinite(e))
            den = int(100 * float(key.split("_")[-1]))
            meta = dict(seed=seed, density=den, layout=key)
            for name, v in dict(
                Space=e,
                E1=e + frozen["E1"] * (k - e),
                E2=e + a * (k - e),
                E2b=e + predict(constrained_rule, x) * (k - e),
                K25=e + 0.25 * (k - e),
            ).items():
                rec = dict(**meta, model=name, h0=macro(v))
                for radius in [10, 50]:
                    sel = (km > 0) & (km < radius)
                    rec[f"pair{radius}"] = macro(v[:, i[sel]] - v[:, j[sel]])
                    if den == 20 and name != "K25":
                        reps[name + "_pair" + str(radius)].append(
                            boot(v[:, i[sel]] - v[:, j[sel]], pair_sw[radius])
                        )
                rows.append(rec)
                if den == 20:
                    reps[name].append(boot(v))
                    for tag, values, bounds in [
                        ("km", 50 * np.expm1(x[..., 0]), [0, 25, 50, 100, 200, np.inf]),
                        ("dz", x[..., 1], [0, 0.3, 0.5, 1, np.inf]),
                    ]:
                        for lo, hi in zip(bounds, bounds[1:]):
                            m = (values >= lo) & (values < hi) & np.isfinite(v)
                            if m.any():
                                regional.append(
                                    dict(
                                        **meta,
                                        model=name,
                                        bin=f"{tag}_{lo}",
                                        E2_weight=a[m].mean(),
                                        rmse=macro(np.where(m, v, np.nan)),
                                    )
                                )
            if den == 20:
                z = np.load(cache / f"dev_{seed}_{key}.npz")["errors"].astype(float)
                np.testing.assert_allclose(z[0], ref[l], atol=0.001)
                for method, v in zip(("original", "constant", "by_lead"), z):
                    for h in range(7):
                        gate.append(
                            dict(**meta, model=method, h=h, rmse=macro(v[:, :, h]))
                        )
                        if h in (0, 6):
                            reps[method + str(h)].append(boot(v[:, :, h]))
    intervals = []
    for name, base0 in (
        [
            (k + "_pair" + str(r), "Space_pair" + str(r))
            for k in ["E1", "E2", "E2b"]
            for r in [10, 50]
        ]
        + [
            ("E1", "Space"),
            ("E2", "Space"),
            ("E2b", "Space"),
            ("E2b", "E2"),
            ("K25", "Space"),
            ("E2", "E1"),
            ("E2", "K25"),
        ]
        + [(k + h, "original" + h) for k in ("constant", "by_lead") for h in ("0", "6")]
    ):
        t, s = np.percentile(
            np.mean(reps[name], 0) - np.mean(reps[base0], 0), [2.5, 97.5], axis=1
        ).T
        intervals.append(
            dict(
                model=name, reference=base0, t_lo=t[0], t_hi=t[1], s_lo=s[0], s_hi=s[1]
            )
        )
    for name, vals in [
        ("intervals", intervals),
        ("gates", gate),
        ("mean", rows),
        ("regions", regional),
    ]:
        pd.DataFrame(vals).to_csv(
            out / (name + ".csv"), index=False, float_format="%.6f"
        )


def constrained():
    from scipy.optimize import minimize

    frozen = json.loads((out / "frozen.json").read_bytes())
    arr = np.stack([np.load(cache / f"k_cal_{k}.npy") for k in primary])
    e = np.stack(
        [
            [np.load(cache / f"cal_{s}_{k}.npz")["errors"][0, :, :, 0] for k in primary]
            for s in seeds
        ]
    ).astype(float)
    rule = frozen["E2"]
    z = np.clip((arr[..., 1:] - rule["mu"]) / rule["sd"], -4, 4)
    diff = arr[..., 0] - e
    i, j = np.triu_indices(len(cg), 1)
    km = np.linalg.norm(cg[i, :2] - cg[j, :2], axis=1) * 1000

    def metrics(b):
        a = np.clip(b[0] + z @ b[1:], 0, 0.5)
        v = e + a * diff
        scores = [macro(v)]
        for radius in (10, 50):
            m = (km > 0) & (km < radius)
            scores.append(macro(v[..., i[m]] - v[..., j[m]]))
        return np.array(scores)

    ref = metrics(np.zeros(4))

    def loss(b):
        return metrics(b)[0] + 0.1 * b[1:] @ b[1:]

    res = minimize(
        loss,
        [0.05, 0, 0, 0],
        method="SLSQP",
        bounds=[(0, 0.5)] + [(-0.5, 0.5)] * 3,
        constraints=dict(type="ineq", fun=lambda b: ref[1:] - metrics(b)[1:]),
        options=dict(maxiter=100, ftol=1e-8),
    )
    print(res.message, res.x, ref, metrics(res.x), flush=True)
    assert res.success and all(metrics(res.x)[1:] <= ref[1:] + 1e-6)
    data_out = dict(
        E2b=dict(rule, coef=res.x.tolist()),
        calibration={
            name: metrics(np.array(b)).tolist()
            for name, b in [
                ("Space", [0] * 4),
                ("E1", [frozen["E1"], 0, 0, 0]),
                ("E2", rule["coef"]),
                ("E2b", res.x),
            ]
        },
    )
    (out / "constrained.json").write_text(json.dumps(data_out, indent=2))


def decompose():
    frozen = json.loads((out / "frozen.json").read_bytes())
    rule = json.loads((out / "constrained.json").read_bytes())["E2b"]
    i, j = np.triu_indices(len(dg), 1)
    km = np.linalg.norm(dg[i, :2] - dg[j, :2], axis=1) * 1000
    rows = []
    for seed in seeds:
        e = np.load(folder(seed) / "errors.npz")["errors"].astype(float)
        for l, key in enumerate(layouts):
            if key not in primary:
                continue
            arr = np.load(cache / f"k_dev_{key}.npy")
            raw = e[l, :, :, 0]
            for name, a in dict(
                Space=0,
                E1=frozen["E1"],
                E2=predict(frozen["E2"], arr[..., 1:]),
                E2b=predict(rule, arr[..., 1:]),
            ).items():
                correction = a * (arr[..., 0] - raw)
                v = raw + correction
                for radius in (10, 50):
                    mask = (km > 0) & (km < radius)
                    u, w = i[mask], j[mask]
                    common = (v[:, u] + v[:, w]) / 2
                    contrast = v[:, u] - v[:, w]
                    delta = correction[:, u] - correction[:, w]
                    before = raw[:, u] - raw[:, w]
                    p = np.nanmean(delta**2)
                    cross = 2 * np.nanmean(delta * before)
                    np.testing.assert_allclose(
                        np.nanmean(contrast**2) - np.nanmean(before**2),
                        p + cross,
                        atol=1e-7,
                    )
                    rows.append(
                        dict(
                            seed=seed,
                            layout=key,
                            model=name,
                            radius=radius,
                            common=macro(common),
                            contrast=macro(contrast),
                            correction_mse=p,
                            cross=cross,
                            net_mse=p + cross,
                        )
                    )
    pd.DataFrame(rows).to_csv(
        out / "pair_components.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    steps = {
        "cal": lambda: model_pass(False),
        "kr": lambda: kriging(False),
        "freeze": fit,
        "constraint": constrained,
        "dev": lambda: (kriging(True), model_pass(True)),
        "evaluate": evaluate,
        "pairs": decompose,
    }
    parser.add_argument("step", choices=["all", *steps])
    choice = parser.parse_args().step
    with threadpool_limits(2):
        for name, fn in steps.items():
            if choice in ("all", name):
                fn()
