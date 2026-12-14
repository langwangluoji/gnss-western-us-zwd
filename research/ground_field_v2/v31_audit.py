"""Frozen Space: 2019 development diagnostics. Run gates first, then report."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

base = Path("artifacts/ground_field_v2")
run = base / "tongji_v3/formal_01"
tmp = base / "v31_audit"
out = Path("experiments/us/20261214_space_audit")
for folder in (tmp, out):
    folder.mkdir(exist_ok=True)
cfg = json.loads((run / "contract.json").read_bytes())
split = cfg["split"]
layouts = split["layouts"]
orig = np.array(cfg["origins"])
data = base / "data_v1"
geo = np.load(data / "geometry.npz")
g = geo["dev"]
sg = geo["train"]
pos = orig - np.load(data / "hours.npy")[0]
train = np.load(data / "train.npy", mmap_mode="r")[:, :, 0]
truth = np.load(data / "dev.npy", mmap_mode="r")[pos, :, 0]
seeds = (17, 42)


def checkpoint(seed):
    return run / f"checkpoints/space_off_mean_{seed}"


def gates():
    import torch
    from gnss_field.ground_field.v3 import StationGraphField, GraphDataset

    torch.set_num_threads(2)
    a = cfg["normalization"]
    ds = GraphDataset(
        data,
        split["fit"],
        a["mean"][:1],
        a["std"][:1],
        device="cuda",
        calibration=split["calibration"],
        paired_layout=True,
    )
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(
                checkpoint(seed) / "best.pt", map_location="cpu", weights_only=True
            )
        )
        with np.load(checkpoint(seed) / "errors.npz") as ar:
            assert list(ar["layouts"]) == list(layouts) and np.array_equal(
                ar["origins"], orig
            )
            ref = ar["errors"][..., [0, 6]]
        capture = []
        net.read.register_forward_pre_hook(
            lambda m, args: capture.append(args) if args[-1] == "adaptive" else None
        )
        with torch.inference_mode():
            for l, (key, c) in enumerate(layouts.items()):
                path = tmp / f"{seed}_{key}.npz"
                if path.exists():
                    continue
                records = []
                for t in orig:
                    o, q, y, m = ds.batch(
                        int(t), c, np.arange(len(g)), "dev", leads=(0, 6)
                    )
                    pred, diag = net(o, q, diagnostics=True)
                    query, nodes, hood, _ = capture.pop()

                    def error(mu):
                        return ((mu - y) * ds.std[0]).masked_fill(~m, float("nan"))[0]

                    row = [error(pred.mean)]
                    for mode in ("8", "32", "96", "equal"):
                        z = net.read(query, nodes, hood, mode)[0]
                        row.append(
                            error(
                                net.mu(net.head(query + z)).squeeze(-1).transpose(1, 2)
                            )
                        )
                    gates = diag["space"][0].transpose(0, 1)
                    records.append(
                        torch.stack(row + [gates[..., 0], gates[..., 1]], 0)
                        .cpu()
                        .numpy()
                    )
                arr = np.stack(records, 1)
                delta = np.nanmax(abs(arr[0] - ref[l]))
                print(key, seed, delta, flush=True)
                assert delta < 0.15 and np.array_equal(
                    np.isfinite(arr[0]), np.isfinite(ref[l])
                )
                np.savez(path, arr=arr, delta=delta)


def cached(key):
    return np.load(base / f"spatial_v3_2019/{key}.npz")


def macro(x):
    n = np.isfinite(x).sum(0)
    return np.nanmean(
        np.sqrt(np.nansum(x.astype(float) ** 2, 0) / np.where(n, n, np.nan)), 0
    )


def save(name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.6f")


def axes_probe():
    from research.ground_field_v2.publication_baselines import (
        kriging_operator,
        trend_features,
    )

    kr = json.loads((base / "publication_package1/kriging.json").read_bytes())
    rows = []
    for key, c in layouts.items():
        if not key.endswith("0.2"):
            continue
        s = sg[c]
        raw = train[pos[:, None], c]
        tr = np.array([trend_features(s, t) @ kr["beta"] for t in orig])
        qt = np.array([trend_features(g, t) @ kr["beta"] for t in orig])
        for angle in (-1, 0, 45, 90, 135):
            theta = np.deg2rad(angle)
            mat = (
                np.array(
                    [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
                )
                @ np.diag([1 / np.sqrt(2), np.sqrt(2)])
                if angle >= 0
                else np.eye(2)
            )
            err = []
            for h, v in enumerate(raw):
                ok = np.isfinite(v)
                w, _ = kriging_operator(
                    (s[ok, :2] * 1000) @ mat, (g[:, :2] * 1000) @ mat, kr["selected"]
                )
                err.append(qt[h] + w @ (v[ok] - tr[h, ok]) - truth[h])
            err = np.array(err)
            if angle == -1:
                np.testing.assert_allclose(
                    err, cached(key)["kriging_h"][:, :, 0], atol=0.001
                )
            rows.append(dict(layout=key, angle=angle, h0=macro(err)))
        print(key, flush=True)
    save("B_kernel", rows)


def oriented_pairs():
    # Use fit stations as probes. Compare directional pairs after matching horizontal and vertical separation.
    fit = np.array(split["fit"])
    x = sg[fit, :3].astype(float) * [1000, 1000, 3000]
    i, j = np.triu_indices(len(x), 1)
    dx, dy, dz = (x[i] - x[j]).T
    dist = np.hypot(dx, dy)
    angle = ((np.degrees(np.arctan2(dy, dx)) + 22.5) % 180 // 45).astype(int)
    rows = []
    rng = np.random.default_rng(18)
    for lo in (10, 50, 100):
        for az in range(4):
            for d0 in range(lo, 50 if lo == 10 else lo + 50, 10):
                for h0 in range(0, 500, 100):
                    candidates = np.where(
                        (dist >= d0)
                        & (dist < d0 + 10)
                        & (abs(dz) >= h0)
                        & (abs(dz) < h0 + 100)
                        & (angle == az)
                    )[0]
                    if not len(candidates):
                        continue
                    ids = rng.choice(
                        candidates, min(30, len(candidates)), replace=False
                    )
                    a, b = fit[i[ids]], fit[j[ids]]

                    def inc(t, z):
                        return train[t[:, None], z] - train[t[:, None] - 1, z]

                    def cor(t, lag):
                        u, v = inc(t, a), inc(t - lag, b)
                        valid = np.isfinite(u + v)
                        n = valid.sum(0)

                        def center(w):
                            m = np.where(valid, w, 0.0)
                            return np.where(valid, m - m.sum(0) / n.clip(1), 0.0)

                        u, v = center(u), center(v)
                        return np.where(
                            n >= 80,
                            (u * v).sum(0)
                            / np.sqrt((u * u).sum(0) * (v * v).sum(0)).clip(1e-9),
                            np.nan,
                        )

                    hist = np.arange(25, pos[0] - 24, 12)
                    test = np.arange(pos[0], pos[-1] + 1, 6)
                    lags = np.arange(-24, 25)
                    r = np.stack([cor(hist, l) for l in lags])
                    # both directions use historical lag selection only; truncate at 2018 boundary
                    rt = np.stack([cor(test[test + 24 < len(train)], l) for l in lags])
                    raw = train[test[:, None], a] - train[test[:, None], b]
                    semi = np.full(len(ids), np.nan)
                    available = np.isfinite(raw).any(0)
                    semi[available] = np.nanvar(raw[:, available], 0) / 2
                    for band in [(1, 6), (7, 24)]:
                        mask = (abs(lags) >= band[0]) & (abs(lags) <= band[1])
                        best = np.where(
                            mask[:, None] & np.isfinite(r), r, -np.inf
                        ).argmax(0)
                        for z, l in enumerate(best):
                            if not mask[l] or not np.isfinite(
                                semi[z] + rt[24, z] + rt[l, z]
                            ):
                                continue
                            rows.append(
                                dict(
                                    km=lo,
                                    az=az * 45,
                                    bin=f"{d0}_{h0}",
                                    band=band[1],
                                    r0=rt[24, z],
                                    lag=rt[l, z],
                                    semi=semi[z],
                                    beats=rt[l, z] > rt[24, z],
                                )
                            )
    df = pd.DataFrame(rows)
    save(
        "A_lags",
        df.groupby(["km", "band"])
        .agg(
            n=("r0", "size"),
            sync=("r0", "mean"),
            delayed=("lag", "mean"),
            fraction=("beats", "mean"),
        )
        .reset_index(),
    )
    z = df[df.band == 6].groupby(["km", "bin", "az"]).semi.mean().unstack().dropna()
    save(
        "B_variogram",
        z.groupby(level=0).mean().assign(cells=z.groupby(level=0).size()).reset_index(),
    )


def analog():
    # Fixed nearest-analog forecast. Only 2016-18 reference-station observations are in the library.
    from scipy.spatial.distance import cdist

    rows = []
    for li, (key, c) in enumerate(layouts.items()):
        if not key.endswith("0.2"):
            continue
        s = sg[c]
        z = train[:, c].astype(float) + 77.65618728183 * s[:, 2]
        library = np.arange(24, pos[0] - 6, 6)
        times = np.r_[library, pos]
        predictions = np.zeros((4, len(pos), len(g)))
        for qi, q in enumerate(g):
            delta = (s[:, :2] - q[:2]) * 1000
            km = np.linalg.norm(delta, axis=1)
            ind = np.argsort(km)[:32]
            w = np.maximum(km[ind], 5.0) ** -2
            sector = (
                (np.degrees(np.arctan2(*delta[ind, ::-1].T)) + 45) % 360 // 90
            ).astype(int)
            weights = np.stack(
                [w * (np.arange(32) < 8)] + [w * (sector == k) for k in range(4)], 1
            )
            values = z[:, ind]
            den = np.isfinite(values) @ weights
            v = (np.nan_to_num(values) @ weights) / np.where(den > 0, den, np.nan)
            local = v[:, 0]

            def diff(l):
                return np.nan_to_num(
                    (v[times - l, 1:] - local[times - l, None]) / 20
                ).clip(-4, 4)

            # All methods know same current spatial contrasts, local trend and calendar
            x = np.stack(
                [(local[times] - 90) / 50]
                + [(local[times] - local[times - l]) / 15 for l in (1, 3, 6, 12, 24)]
                + [
                    f(times * 2 * np.pi / p)
                    for f in (np.sin, np.cos)
                    for p in (24, 8766)
                ],
                1,
            )
            x = np.column_stack((np.nan_to_num(x), diff(0)))
            target = local[library + 6] - local[library]
            ok = np.isfinite(target)
            assert ok.sum() >= 32

            def distance(v):
                return cdist(v[len(library) :], v[: len(library)][ok], "sqeuclidean")

            b = distance(x)
            recent = np.mean([distance(diff(l)) for l in (1, 3, 6)], 0)
            long = np.mean([distance(diff(l)) for l in (12, 18, 24)], 0)
            for k, mat in enumerate((b, b + recent, b + long, b + recent + long)):
                predictions[k, :, qi] = target[ok][
                    np.argpartition(mat, 31, axis=1)[:, :32]
                ].mean(1)
        future = np.load(data / "dev.npy", mmap_mode="r")[pos + 6, :, 0]
        current = cached(key)["kriging_h"][:, :, 0] + truth
        for k, name in enumerate(
            ("current", "lag1_6", "lag12_24", "both", "persistence")
        ):
            inc = predictions[k] if k < 4 else np.zeros_like(current)
            rows.append(
                dict(
                    layout=key,
                    method=name,
                    F6=macro(current + inc - future),
                    increment=macro(truth + inc - future),
                )
            )
        np.savez(tmp / f"analog_{key}.npz", inc=predictions)
        print(key, rows[-5:], flush=True)
    save("A_analog", rows)


def summarize():
    scores = []
    effects = []
    gate_rows = []
    blends = []
    reps = {}
    rng = np.random.default_rng(1214)
    days = (orig - orig[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    _, group = np.unique(np.floor(g[:, :2] * 10), axis=0, return_inverse=True)
    ng = group.max() + 1
    sw = rng.multinomial(ng, np.ones(ng) / ng, 1000)[:, group].astype(float)

    def boot(x):
        valid = np.isfinite(x).astype(float)
        den = tw @ valid
        temporal = np.nanmean(
            np.sqrt(
                tw @ np.nan_to_num(x.astype(float) ** 2) / np.where(den, den, np.nan)
            ),
            1,
        )
        n = valid.sum(0)
        rmse = np.sqrt(np.nansum(x.astype(float) ** 2, 0) / np.where(n, n, np.nan))
        spatial = (sw @ np.nan_to_num(rmse)) / (sw @ np.isfinite(rmse).astype(float))
        return np.stack([temporal, spatial])

    for key, c in layouts.items():
        cache = cached(key)
        dist = cache["dist"]
        dz = cache["dz"]
        k = cache["kriging_h"][:, :, 0]
        masks = {"all": np.ones_like(dist, bool)}
        for tag, v, bounds in [
            ("km", dist, [25, 50, 100, 200]),
            ("dz", dz, [300, 500, 1000]),
            ("rough", g[:, 5] * 500, [100, 300]),
            (
                "change",
                abs(np.load(data / "dev.npy", mmap_mode="r")[pos + 6, :, 0] - truth),
                [10],
            ),
        ]:
            for lo, hi in zip([0] + bounds, bounds + [np.inf]):
                masks[f"{tag}_{lo}"] = (v >= lo) & (v < hi)
        month = pd.to_datetime(orig, unit="h").month.to_numpy()
        for i, name in enumerate(["DJF", "MAM", "JJA", "SON"]):
            masks[name] = (month[:, None] % 12) // 3 == i
        density = int(float(key.split("_")[-1]) * 100)
        for seed in seeds:
            with np.load(tmp / f"{seed}_{key}.npz") as f:
                a = f["arr"].astype(float)
                assert f["delta"] < 0.001
            xgb = cache[f"xgb_zwd_{seed}"][:, :, 0]
            e = a[0, :, :, 0]
            w = np.clip((dist - 100) / 100, 0, 1)
            methods = dict(
                space=e,
                kriging=k,
                xgb=xgb,
                half=(k + e) / 2,
                quarter=(0.25 * k + 0.75 * e),
                ramp=e + w * (k - e),
                switch=np.where(dist >= 200, k, e),
                xgb_half=(xgb + e) / 2,
            )
            for h, lead in enumerate((0, 6)):
                gs = a[5:, ..., h]
                assert np.all((gs >= 0) & (gs <= 1)) and (gs[0] >= gs[1]).all()
                for idx, name in enumerate(("adaptive", "8", "32", "96", "equal")):
                    v = a[idx, :, :, h]
                    scores.append(
                        dict(
                            layout=key,
                            density=density,
                            seed=seed,
                            lead=lead,
                            mode=name,
                            rmse=macro(v),
                        )
                    )
                    if density == 20:
                        reps.setdefault(f"D{lead}_{name}", []).append(boot(v))
                for label, mask in masks.items():
                    valid = mask & np.isfinite(a[0, :, :, h])
                    if not valid.any():
                        continue
                    g32, g8 = gs[:, valid].mean(1)
                    gate_rows.append(
                        dict(
                            layout=key,
                            density=density,
                            seed=seed,
                            lead=lead,
                            bin=label,
                            n=valid.sum(),
                            fine=g8,
                            mid=g32 - g8,
                            broad=1 - g32,
                        )
                    )
            for name, v in methods.items():
                if density == 20:
                    reps.setdefault("C_" + name, []).append(boot(v))
            for label in [
                "all",
                "km_0",
                "km_25",
                "km_50",
                "km_100",
                "km_200",
                "dz_1000",
            ]:
                valid = masks[label] & np.isfinite(e)
                if valid.any():
                    blends.append(
                        dict(
                            layout=key,
                            density=density,
                            seed=seed,
                            bin=label,
                            n=valid.sum(),
                            corrK=np.corrcoef(e[valid], k[valid])[0, 1],
                            corrX=np.corrcoef(e[valid], xgb[valid])[0, 1],
                            **{
                                name: macro(np.where(valid, v, np.nan))
                                for name, v in methods.items()
                            },
                        )
                    )
    for name, vec in reps.items():
        ref = name.split("_")[0] + ("_space" if name.startswith("C") else "_adaptive")
        if name == ref:
            continue
        delta = np.mean(vec, 0) - np.mean(reps[ref], 0)
        t, s = np.percentile(delta, [2.5, 97.5], axis=1).T
        effects.append(
            dict(name=name, reference=ref, t_lo=t[0], t_hi=t[1], s_lo=s[0], s_hi=s[1])
        )
    for name, rows in [
        ("D_intervention", scores),
        ("D_gates", gate_rows),
        ("C_blends", blends),
        ("CD_intervals", effects),
    ]:
        save(name, rows)


def swap():
    import torch
    from gnss_field.ground_field.v3 import StationGraphField, GraphDataset

    torch.set_num_threads(2)
    a = cfg["normalization"]
    ds = GraphDataset(
        data,
        split["fit"],
        a["mean"][:1],
        a["std"][:1],
        device="cuda",
        calibration=split["calibration"],
        paired_layout=True,
    )
    rows = []
    for seed in seeds:
        net = StationGraphField(ds.mean, ds.std, adaptive_time=False).cuda().eval()
        net.load_state_dict(
            torch.load(
                checkpoint(seed) / "best.pt", map_location="cpu", weights_only=True
            )
        )
        capture = []
        net.read.register_forward_pre_hook(
            lambda m, args: capture.append(args) if args[-1] == "adaptive" else None
        )
        with torch.inference_mode():
            for key, c in layouts.items():
                if not key.endswith("0.2"):
                    continue
                records = []
                for t in orig:
                    o, q, y, m = ds.batch(
                        int(t), c, np.arange(len(g)), "dev", leads=(0, 6)
                    )
                    pred, diag = net(o, q, diagnostics=True)
                    query, nodes, hood, _ = capture.pop()

                    def error(mu):
                        return ((mu - y) * ds.std[0]).masked_fill(~m, float("nan"))[0]

                    row = [error(pred.mean)]
                    b = [net.read(query, nodes, hood, k)[0] for k in ("8", "32", "96")]
                    gate = diag["space"]
                    for r in (
                        gate,
                        gate.mean(2, keepdim=True),
                        gate.roll(73, 2),
                        gate.flip(1),
                    ):
                        z = (
                            b[2]
                            + r[..., 0:1] * (b[1] - b[2])
                            + r[..., 1:2] * (b[0] - b[1])
                        )
                        row.append(
                            error(
                                net.mu(net.head(query + z)).squeeze(-1).transpose(1, 2)
                            )
                        )
                    records.append(torch.stack(row, 0).cpu().numpy())
                arr = np.stack(records, 1)
                np.testing.assert_allclose(arr[0], arr[1], atol=0.001)
                for name, v in zip(
                    ("learned", "mean_query", "roll_query", "swap_lead"), arr[1:]
                ):
                    h, f = macro(v)
                    rows.append(dict(layout=key, seed=seed, mode=name, h0=h, F6=f))
                print(seed, key, flush=True)
    save("D_swap", rows)


def subgroups():
    rows = []
    for key in layouts:
        if not key.endswith("0.2"):
            continue
        future = np.load(data / "dev.npy", mmap_mode="r")[pos + 6, :, 0]
        delta = future - truth
        current = cached(key)["kriging_h"][:, :, 0] + truth
        inc = np.load(tmp / f"analog_{key}.npz")["inc"]
        for name, mask in [("strong", abs(delta) > 10), ("ordinary", abs(delta) <= 10)]:
            for k, label in enumerate(("current", "lag1_6", "lag12_24", "both")):
                err = current + inc[k] - future
                rows.append(
                    dict(
                        layout=key,
                        group=name,
                        method=label,
                        n=mask.sum(),
                        F6=macro(np.where(mask, err, np.nan)),
                    )
                )
    save("A_change", rows)
    # Orientation by season for the same geometry cells. Use synchronous pairs independent of lag selection.
    fit = np.asarray(split["fit"])
    x = sg[fit, :3].astype(float) * [1000, 1000, 3000]
    i, j = np.triu_indices(len(x), 1)
    dx, dy, dz = (x[i] - x[j]).T
    dist = np.hypot(dx, dy)
    angle = ((np.degrees(np.arctan2(dy, dx)) + 22.5) % 180 // 45).astype(int)
    rng = np.random.default_rng(18)
    rows = []
    for lo in (10, 50, 100):
        for az in range(4):
            for d0 in range(lo, 50 if lo == 10 else lo + 50, 10):
                for h0 in range(0, 500, 100):
                    ids = np.where(
                        (dist >= d0)
                        & (dist < d0 + 10)
                        & (abs(dz) >= h0)
                        & (abs(dz) < h0 + 100)
                        & (angle == az)
                    )[0]
                    if not len(ids):
                        continue
                    idx = rng.choice(ids, min(30, len(ids)), replace=False)
                    a, b = fit[i[idx]], fit[j[idx]]
                    raw = train[pos[:, None], a] - train[pos[:, None], b]
                    for si, season in enumerate(["DJF", "MAM", "JJA", "SON"]):
                        v = raw[(pd.to_datetime(orig, unit="h").month % 12) // 3 == si]
                        v = v[:, np.isfinite(v).sum(0) >= 20]
                        if v.size:
                            rows.append(
                                dict(
                                    km=lo,
                                    az=az * 45,
                                    bin=f"{d0}_{h0}",
                                    season=season,
                                    semi=np.nanvar(v, 0).mean() / 2,
                                )
                            )
    z = (
        pd.DataFrame(rows)
        .pivot(index=["km", "season", "bin"], columns="az", values="semi")
        .dropna()
    )
    save(
        "B_season",
        z.groupby(level=[0, 1])
        .mean()
        .assign(cells=z.groupby(level=[0, 1]).size())
        .reset_index(),
    )


if __name__ == "__main__":
    import argparse

    tasks = dict(
        gates=[gates],
        directions=[axes_probe, oriented_pairs],
        analog=[analog],
        report=[summarize],
        swap=[swap],
        subgroups=[subgroups],
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*tasks, "all"])
    task = parser.parse_args().task
    for name, functions in tasks.items():
        if task in ("all", name):
            with threadpool_limits(1 if name == "analog" else 2):
                for fn in functions:
                    fn()
