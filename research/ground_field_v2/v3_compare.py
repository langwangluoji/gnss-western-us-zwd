"""Compare completed 2019 formal runs with historical paired baselines."""

import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

root = Path("artifacts/ground_field_v2")
local = root / "tongji_v3"
run = local / "formal_01"
out = Path("experiments/us/20261212_station_graph")
import hashlib

manifest = json.loads((run / "remote_hashes.json").read_bytes())
if len(manifest) != 730:
    raise ValueError("Incomplete formal_01 inventory")
for filename, digest in manifest.items():
    if hashlib.sha256((run / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(filename)
records = [json.loads(p.read_bytes()) for p in sorted((run / "checkpoints").glob("*/done.json"))]
assert len(records) == 38
arm = {}
for r in records:
    if r["stage"] == "scale":
        continue
    name = r["arm"] + ("_" + r["physics"] if r["physics"] != "off" else "")
    if r["stage"] == "factor":
        name += "_rank64"
    folder = run / "checkpoints" / f"{r['arm']}_{r['physics']}_{r['stage']}_{r['seed']}"
    arm.setdefault(name, {})[r["seed"]] = (r, folder / "errors.npz")
for name, folder, sub in [
    ("hybrid", "refinement_v4_backbone", "hybrid"),
    ("oldTP", "refinement_v5_meteo_st_gen", "tp"),
]:
    arm[name] = {
        seed: (None, root / folder / "mean" / f"{sub}_{seed}" / "mean_evaluation.npz")
        for seed in (17, 42)
    }

with np.load(arm["hybrid"][17][1]) as a:
    layouts = a["layouts"].tolist()
    origins = a["origins"]
    valid = a["mask"].astype(bool)
assert valid.shape == (9, 180, 223, 7)
geo = np.load(root / "data_v1/geometry.npz")["dev"]
i, j = np.triu_indices(len(geo), 1)
distance = np.linalg.norm(geo[i, :2] - geo[j, :2], axis=1) * 1000
keep = (distance > 0) & (distance < 50)
i, j = i[keep], j[keep]
rng = np.random.default_rng(20261213)
days = (origins - origins[0]) // 24
starts = rng.integers(365, size=(1000, 53))
blocks = ((starts[:, :, None] + np.arange(7)) % 365).reshape(1000, -1)[:, :365]
tw = np.stack([np.bincount(v, minlength=365)[days] for v in blocks]).astype(float)
_, group = np.unique(np.floor(geo[:, :2] * 10), axis=0, return_inverse=True)
ng = group.max() + 1
sw = rng.multinomial(ng, np.ones(ng) / ng, 1000)[:, group].astype(float)
main = np.array([k.endswith("_0.2") for k in layouts])


def macro(e):
    n = np.isfinite(e).sum(1)
    return np.nanmean(np.sqrt(np.nansum(e**2, 1) / np.where(n, n, np.nan)), axis=1)


def boot(e):
    err = e[main].transpose(1, 0, 2, 3).reshape(180, -1)
    den = tw @ np.isfinite(err).astype(float)
    time = np.sqrt((tw @ np.nan_to_num(err**2)) / np.where(den, den, np.nan))
    time = np.nanmean(time.reshape(1000, 3, 223, 7), axis=(1, 2))
    n = np.isfinite(e[main]).sum(1)
    station = np.sqrt(np.nansum(e[main] ** 2, 1) / np.where(n, n, np.nan))
    space = np.nanmean((sw @ np.nan_to_num(station)) / (sw @ np.isfinite(station).astype(float)), axis=0)
    return np.stack([time, space])


data = {}
reps = {}
with threadpool_limits(2):
    for name, models in arm.items():
        if set(models) != {17, 42}:
            raise ValueError(name)
        rows = []
        for seed in (17, 42):
            r, path = models[seed]
            row = {"seed": seed}
            if r:
                curves = np.array([r["by_layout"][k]["rmse"] for k in layouts])
                row["step"] = r["step"]
                if name.endswith("_rank64"):
                    row["prob"] = {
                        m: float(np.mean([r["by_layout"][k][m] for k in layouts if k.endswith("_0.2")]))
                        for m in ["independent_crps", "joint_crps", "coverage90"]
                    }
            if not path.exists():
                raise FileNotFoundError(path)
            else:
                with np.load(path) as a:
                    assert a["layouts"].tolist() == layouts and np.array_equal(a["origins"], origins)
                    e = a["errors"].astype(float)
                    if "mask" in a:
                        e[~a["mask"].astype(bool)] = np.nan
                    assert np.array_equal(np.isfinite(e), valid), name
                if r:
                    np.testing.assert_allclose(macro(e), curves, atol=1e-5)
                curves = macro(e)
                if not name.endswith("_rank64"):
                    reps.setdefault(name, []).append(boot(e))
                    delta = e[main, :, :, 6] - e[main, :, :, 0]
                    row["pair"] = [
                        float(macro(v[:, :, i] - v[:, :, j]).mean()) for v in (e[main, :, :, 0], delta)
                    ]
            row["curve"] = curves.reshape(3, 3, 7).mean(0).tolist()
            rows.append(row)
        data[name] = rows
        x = np.mean([v["curve"] for v in rows], 0)
        print(
            name,
            x[:, [0, 6]].round(4).flatten(),
            x.mean(1).round(4),
            np.mean([v.get("pair", [0]) for v in rows], 0).round(4),
        )
        if name.endswith("_rank64"):
            print([v["prob"] for v in rows])
diff = {}
for a, b in [
    ("joint", "hybrid"),
    ("space", "hybrid"),
    ("joint", "space"),
    ("joint", "fixed"),
    ("both", "direct"),
    ("tp", "joint"),
    ("tp", "oldTP"),
] + [(s + "_" + m, s) for s in ("joint", "tp") for m in ("free", "fixed", "dynamic")]:
    if a not in reps:
        continue
    d = np.mean(reps[a], 0) - np.mean(reps[b], 0)
    ci = np.quantile(np.stack([d[:, :, 0], d[:, :, -1], d.mean(2)], -1), [0.025, 0.975], axis=1)
    diff[a + "-" + b] = ci.tolist()
    print(a, b, ci.round(4).reshape(-1))
(out / "comparison.json").write_text(
    json.dumps(dict(models=data, intervals=diff), indent=2, allow_nan=False)
)
