"""Fit diagnostic linear probes on internal stations only. Never use dev labels as features."""

from inputs import here, out, cache, layouts, cal, geom, hours, orig, joint, sha
import sys, numpy as np, pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(here.parent / "20261215_v37_dynamics"))
from audit import bootstrap
from score import macro

ref = np.load(joint.root / "data_v1/train.npy", mmap_mode="r")[:, :, 0]
audit = pd.read_csv(here / "audit.csv").set_index(["seed", "layout", "fit"])


def inputs(seed, name, fit):
    path = out / f"{seed}_{name}_{fit}.npz"
    record = audit.loc[seed, name, fit]
    assert (
        sha(path) == record.innovations_sha
        and sha(cache / path.name) == record.archive_sha
    )
    u = np.load(path)
    a = np.load(cache / path.name)
    np.testing.assert_array_equal(u["ends"], a["ends"])
    ticks = a["ends"] - hours[0]
    if fit:
        assert a["ends"].max() + 6 < 429528
    else:
        np.testing.assert_array_equal(a["ends"], orig)
    ids = np.array(layouts[name])
    q = geom["train"][cal] if fit else geom["dev"]
    g = geom["train"][ids]
    offsets = np.array(
        [[0, 0], [-120, 0], [120, 0], [0, -120], [0, 120], [-240, 0], [240, 0]]
    )
    xy = q[:, None, :2] * 1000 + offsets
    r = cdist(xy.reshape(-1, 2), g[:, :2] * 1000).reshape(len(q), len(offsets), -1)
    dh = (g[None, :, 2] - q[:, None, 2]) * 3.0
    w = np.exp(-0.5 * (r / 75) ** 2 - 0.7 * abs(dh[:, None, :])) * (r <= 180)
    w = w.reshape(-1, len(ids)).T
    elevate = np.exp(np.clip(g[:, 2] * 1.5, -1, 1))

    def read(age):
        assert age >= 0
        return ref[(ticks - age)[:, None], ids]

    z = read(0)
    local = []
    directions = []
    for lag in [1, 3, 6, 12]:
        diff = z - read(lag)
        mass = np.isfinite(diff).astype(float) @ w
        val = (np.nan_to_num(diff) * elevate) @ w
        val = (val / mass.clip(1e-6)).reshape(len(ticks), len(q), -1) * np.exp(
            -1.5 * q[None, :, 2:3]
        )
        local.append(val[:, :, :1])
        directions.append(val[:, :, 1:])
    base = a["data"][:, :, 0, :14]
    return (
        dict(
            base=base,
            innovation=u["u"],
            local=np.concatenate(local, -1),
            direction=np.concatenate(directions, -1),
        ),
        a["errors"],
    )


modes = {
    "scales": ["base"],
    "innovation": ["base", "innovation"],
    "local": ["base", "local"],
    "regional": ["base", "local", "direction"],
    "combined": ["base", "local", "direction", "innovation"],
}


def main():
    blocks = {}
    rows = []
    for seed in [17, 42]:
        fit = [inputs(seed, k, 1) for k in sorted(layouts)]
        y = np.concatenate([a for _, a in fit]).reshape(-1, 7).astype(float)
        models = {}
        for mode, cols in modes.items():
            x = np.concatenate(
                [np.concatenate([d[k] for k in cols], -1) for d, _ in fit]
            )
            x = x.reshape(-1, x.shape[-1]).astype(float)
            center = x.mean(0)
            scale = x.std(0).clip(1e-6)
            x = np.c_[(x - center) / scale, np.ones(len(x))]
            coefs = []
            for h in range(7):
                m = np.isfinite(y[:, h])
                a = x[m]
                penalty = np.eye(x.shape[1]) * 0.01 * len(a)
                penalty[-1, -1] = 0
                coefs.append(np.linalg.solve(a.T @ a + penalty, a.T @ y[m, h]))
            models[mode] = (center, scale, np.stack(coefs, 1))
        del fit
        result = {k: [] for k in ["raw", *modes]}
        for name in sorted(layouts):
            features, e = inputs(seed, name, 0)
            result["raw"].append(e)
            for mode, cols in modes.items():
                c, s, b = models[mode]
                z = (np.concatenate([features[k] for k in cols], -1) - c) / s
                assert np.isfinite(z).all()
                result[mode].append(e - (z @ b[:-1] + b[-1]))
        for k, arr in result.items():
            a = np.stack(arr)
            if k == "scales":
                np.testing.assert_allclose(
                    a, np.load(cache / f"scales_{seed}.npy"), atol=0.0005
                )
            saved = []
            for j, pct in enumerate([10, 20, 40, 60, 80]):
                h = macro(a[j::5])
                saved.append(bootstrap(a[j::5]))
                rows.append([seed, k, pct, *h, h[1:].mean()])
            blocks[k, seed] = np.mean(saved, 0)
            print(seed, k, flush=True)
    df = pd.DataFrame(
        rows, columns="seed mode pct h0 h1 h2 h3 h4 h5 h6 mean1_6".split()
    )
    print(df.groupby("mode").mean(numeric_only=True)[["h0", "mean1_6", "h6"]])
    df.to_csv(here / "probe.csv", index=False, float_format="%.7f")
    pairs = []
    for k in modes:
        for base in ["raw", "scales", "local", "regional"]:
            if k == base:
                continue
            a = np.stack([blocks[k, s] - blocks[base, s] for s in (17, 42)])
            for i, metric in enumerate(["h0", "mean1_6", "h6"]):
                v = a[:, :, i].mean(0)
                pairs.append(
                    [
                        k,
                        base,
                        metric,
                        *a[:, 0, i],
                        v[0],
                        *np.quantile(v[1:], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        pairs, columns="mode ref metric seed17 seed42 diff lo hi".split()
    ).to_csv(here / "probe_pairs.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
