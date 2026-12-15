"""E2.1: causal lag probes with disjoint station groups and fixed forecast origins."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
data = root / "data_v1"
run = root / "tongji_v3/formal_01"
cfg = json.loads((run / "contract.json").read_bytes())
sp = cfg["split"]
geo = np.load(data / "geometry.npz")
meta = pd.read_csv(
    data / "split.csv", dtype={"station": str}, keep_default_na=False
).set_index("station")


def groups(role):
    return meta.loc[geo[role + "_ids"]].physical_group.to_numpy()


hours = np.load(data / "hours.npy")
assert (np.diff(hours) == 1).all()


def start(year):
    return int(np.datetime64(f"{year}-01-01", "h").astype(int)) - hours[0]


z = np.load(data / "train.npy", mmap_mode="r")[:, :, 0]
dev = np.load(data / "dev.npy", mmap_mode="r")[:, :, 0]
dates = [
    np.arange(start(2016) + 24, start(2018) - 6, 49),
    np.arange(start(2018) + 6, start(2019) - 6, 49),
    np.array(cfg["origins"]) - hours[0],
]
assert dates[-1].min() >= start(2019) and dates[-1].max() + 6 < start(2020)
layouts = list(sp["layouts"])
used = np.unique(np.concatenate(list(sp["layouts"].values())))
assert set(used) <= set(sp["fit"])
used_groups = set(groups("train")[used])
pool = np.array([i for i in sp["fit"] if groups("train")[i] not in used_groups])
g = groups("train")[pool]
test_groups = np.random.default_rng(1215).permutation(np.unique(g))[:60]
qs = [
    pool[~np.isin(g, test_groups)],
    pool[np.isin(g, test_groups)],
    np.arange(len(geo["dev"])),
]
assert not set(groups("train")[qs[0]]) & set(groups("train")[qs[1]])
assert not set(groups("dev")) & set(groups("train"))
print("query counts", list(map(len, qs)), "origins", list(map(len, dates)), flush=True)


def features(obs, c, q, t):
    # Use a common support for t, t-1, t-3 and t-6 in every comparison.
    xy = (c[None, :, :2] - q[:, None, :2]) * 1000
    d = np.linalg.norm(xy, axis=-1)
    u = xy / d.clip(1e-4)[..., None]
    raw = obs[
        t[:, None, None] - np.array([0, 1, 3, 6])[None, :, None], np.arange(len(c))
    ]
    ok = np.isfinite(raw).all(1).astype(float)
    raw = np.nan_to_num(raw).astype(float)
    phase = (hours[t, None] % 8766) * 2 * np.pi / 8766
    day = hours[t, None] * 2 * np.pi / 24
    base = [
        q[:, 2][None],
        q[:, -1][None],
        np.sin(phase),
        np.cos(phase),
        np.sin(day),
        np.cos(day),
    ]
    past = [[] for _ in range(3)]
    direction = [[] for _ in range(3)]
    for scale in (30, 120, 300):
        w = np.exp(-d.astype(float) / scale)
        den = (ok @ w.T).clip(1e-12)

        def avg(x):
            return (ok * x) @ w.T / den

        now = avg(raw[:, 0])
        if scale == 30:
            anchor = now
        base.extend([now, avg(c[:, 2]) - q[:, 2], np.log(den)])
        for k in range(3):
            past[k].append(avg(raw[:, 0] - raw[:, k + 1]))
        for axis in (0, 1):
            a = u[:, :, axis] * w
            center = ok @ a.T / den

            def moment(x):
                return (ok * x) @ a.T / den - center * avg(x)

            base.append(moment(raw[:, 0]))
            for k in range(3):
                direction[k].append(moment(raw[:, 0] - raw[:, k + 1]))
    return (
        np.stack(np.broadcast_arrays(*base), -1),
        np.array(past).transpose(2, 3, 0, 1),
        np.array(direction).transpose(2, 3, 0, 1),
        anchor,
    )


def variants(f, seed):
    b, p, a, _ = f

    def join(x):
        return np.concatenate([b, x.reshape(*b.shape[:2], -1)], -1)

    yield "sync", b
    for k in range(3):
        yield ["lag1", "lag3", "lag6"][k], join(p[:, :, k])
    yield "history", join(p)
    both = np.concatenate([p, a], -1)
    yield "direction", join(both)
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1, 1], size=(len(b), 1, 1, 1))
    yield "flipped", join(np.concatenate([p, a * sign], -1))
    perm = rng.random((len(b), 1, 3, 1)).argsort(2)
    yield "unordered", join(np.take_along_axis(both, perm, axis=2))


def fit(x, y):
    a = x.reshape(-1, x.shape[-1])
    mu = a.mean(0)
    sd = a.std(0).clip(1e-6)

    def design(v):
        s = (v - mu) / sd
        return np.concatenate([np.ones((*s.shape[:-1], 1)), s], -1)

    a = design(a)
    co = []
    for h in range(6):
        v = y[..., h].ravel()
        m = np.isfinite(v)
        mat = a[m]
        reg = np.eye(mat.shape[1]) * len(mat) * 0.001
        reg[0, 0] = 0
        co.append(np.linalg.solve(mat.T @ mat + reg, mat.T @ v[m]))
    return lambda test: design(test) @ np.stack(co, 1)


def macro(e):
    n = np.isfinite(e).sum(0)
    return np.nanmean(np.sqrt(np.nansum(e**2, 0) / np.where(n, n, np.nan)), 0)


rows = []
blocks = {}
for i, key in enumerate(layouts):
    c = np.array(sp["layouts"][key])
    models = {}
    for k, (t, idx) in enumerate(zip(dates, qs)):
        role = "dev" if k == 2 else "train"
        q = geo[role][idx]
        f = features(z[:, c], geo["train"][c], q, t)
        y = (dev if k == 2 else z)[
            t[:, None, None] + np.arange(1, 7), idx[:, None]
        ] - f[-1][..., None]
        errors = {}
        for name, x in variants(f, 1215 + 10 * i + k):
            if k == 0:
                models[name] = fit(x, y)
            else:
                errors[name] = models[name](x) - y
        if k == 0:
            continue
        if k == 2:
            for seed in (17, 42):
                with np.load(
                    run / f"checkpoints/joint_off_mean_{seed}/errors.npz"
                ) as ref:
                    assert ref["layouts"][i] == key and np.array_equal(
                        ref["origins"], hours[t]
                    )
                    err = ref["errors"][i, :, :, 1:].astype(float)
                    assert np.array_equal(np.isfinite(err), np.isfinite(y))
                    errors[f"joint{seed}"] = err
                errors[f"plus{seed}"] = err + errors["direction"] - errors["history"]
        for name, e in errors.items():
            for group, mask in [
                ("all", np.ones(len(q), bool)),
                ("high", q[:, 2] >= 0.5),
                ("low", q[:, 2] < 0.5),
            ]:
                if mask.any():
                    scores = macro(e[:, mask])
                    rows.append(
                        [2017 + k, key, key[-3:], group, name, *scores, scores.mean()]
                    )
            if key.endswith("0.2"):
                blocks.setdefault((k, name), []).append(e)
    print(key, flush=True)
df = pd.DataFrame(
    rows,
    columns=[
        "year",
        "layout",
        "density",
        "group",
        "method",
        *[f"f{i}" for i in range(1, 7)],
        "mean",
    ],
)
assert df.notna().all().all()
df.to_csv(out / "scores.csv", index=False)
print(
    df.query("group=='all'")
    .groupby(["year", "density", "method"])["mean"]
    .mean()
    .unstack()
    .round(4)
    .to_string()
)

# Paired bootstrap with the same origin weights across stations, layouts and models.
records = []
for k in (1, 2):
    n = len(dates[k])
    ids = np.arange(n) // 4
    count = ids.max() + 1
    rng = np.random.default_rng(1215)
    w = np.vstack(
        [np.ones(count), rng.multinomial(count, np.ones(count) / count, size=1000)]
    )[:, ids]

    def boot(es):
        e = np.stack(es, 1)

        def agg(a):
            return (w @ a.reshape(n, -1)).reshape(len(w), 3, -1, 6)

        den = agg(np.isfinite(e))
        return np.nanmean(
            np.sqrt(agg(np.nan_to_num(e) ** 2) / np.where(den > 0, den, np.nan)), 2
        ).mean(1)

    b = {name: boot(es) for (year, name), es in blocks.items() if year == k}
    pairs = [
        ("history", "sync"),
        ("direction", "history"),
        ("direction", "flipped"),
        ("direction", "unordered"),
    ]
    if k == 2:
        pairs.extend([(f"plus{s}", f"joint{s}") for s in (17, 42)])
    for a, ref in pairs:
        d = b[a] - b[ref]
        for h, v in [("F1-6", d.mean(1)), ("F6", d[:, -1])]:
            records.append(
                [2017 + k, a, ref, h, v[0], *np.quantile(v[1:], [0.025, 0.975])]
            )
ci = pd.DataFrame(
    records, columns=["year", "method", "ref", "lead", "delta", "lo", "hi"]
)
ci.to_csv(out / "intervals.csv", index=False)
print(ci.round(4).to_string(index=False))
