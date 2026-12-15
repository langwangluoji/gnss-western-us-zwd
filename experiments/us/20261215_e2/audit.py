"""Paired, pre-2020 diagnostics. Run from repo root."""

from pathlib import Path
import numpy as np
import pandas as pd
import json

out = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
r = root / "tongji_v3"
data = root / "data_v1"
cfg = json.loads((r / "formal_01/contract.json").read_bytes())
geo = np.load(data / "geometry.npz")
hours = np.load(data / "hours.npy")
orig = np.array(cfg["origins"])
assert min(orig) >= np.datetime64("2019-01-01", "h").astype(int) and max(
    orig
) + 6 < np.datetime64("2020-01-01", "h").astype(int)
t = orig - hours[0]
y = (
    np.load(data / "dev.npy", mmap_mode="r")[t[:, None] + np.arange(7), :, 0]
    .transpose(0, 2, 1)
    .astype(float)
)
raw = np.load(data / "train.npy", mmap_mode="r")
arms = ["joint", "space", "tcn_fixed", "tcn_memory", "cross_memory"]
labels = list(cfg["split"]["layouts"])


def read(a, s):
    path = (
        r
        / ("formal_01" if a in arms[:2] else "e1_results")
        / "checkpoints"
        / f"{a}_off_mean_{s}"
        / "errors.npz"
    )
    with np.load(path) as z:
        assert np.array_equal(z["origins"], orig) and list(z["layouts"]) == labels
        e = z["errors"].astype(float)
        assert np.array_equal(np.isfinite(e), np.broadcast_to(np.isfinite(y), e.shape))
        return e


errors = {a: np.stack([read(a, s) for s in (17, 42)]) for a in arms}


def score(x):
    n = np.isfinite(x).sum(0)
    return np.sqrt(np.nansum(x * x, 0)[n > 0] / n[n > 0]).mean()


rows = []
mix = []
for i, key in enumerate(labels):
    ids = np.array(cfg["split"]["layouts"][key])
    assert set(ids) <= set(cfg["split"]["fit"])
    g = geo["dev"]
    d = np.linalg.norm(g[:, None, :2] - geo["train"][ids, :2], axis=-1) * 1000
    near = d.min(1) < 30
    high = g[:, 2] >= 0.5
    change = abs(raw[t[:, None], ids, 0] - raw[t[:, None] - 3, ids, 0])
    event = np.nanmedian(change, axis=1)
    fast = event >= np.quantile(event, 0.75)
    # Use training-only thresholds for a prospective event rule.
    hist = raw[
        : np.searchsorted(hours, np.datetime64("2019-01-01", "h").astype(int)), :, 0
    ][:, ids]
    change_train = abs(hist[3:] - hist[:-3])
    threshold = np.quantile(
        np.nanmedian(change_train[np.isfinite(change_train).any(1)], axis=1), 0.75
    )
    event_gate = (event >= threshold)[:, None, None]
    base = errors["joint"][:, i]
    alt = errors["tcn_fixed"][:, i]
    for j in range(2):
        for mode, pred in dict(
            joint=base[j],
            joint2=base.mean(0),
            space2=errors["space"][:, i].mean(0),
            mixed=(base[j] + alt[1 - j]) / 2,
            high_gate=np.where(high[:, None], alt[j], base[j]),
            event_gate=np.where(event_gate, alt[j], base[j]),
            cross_mix=(base[j] + errors["cross_memory"][1 - j, i]) / 2,
        ).items():
            mix.append(
                [key, key[-3:], j, mode, *[score(pred[..., k]) for k in range(7)]]
            )
    groups = dict(
        all=True,
        fast=fast[:, None],
        quiet=~fast[:, None],
        near=near,
        far=~near,
        high=high,
        low=~high,
    )
    for j, seed in enumerate((17, 42)):
        for name, v in errors.items():
            e = v[j, i]
            for tag, mask in groups.items():
                a = np.where(mask, e[..., 0], np.nan)
                b = np.where(mask, e[..., 6], np.nan)
                valid = np.isfinite(a + b)
                a, b = [np.where(valid, x, np.nan) for x in (a, b)]
                dy = np.where(valid, y[..., 6] - y[..., 0], np.nan)
                inc = b - a
                rows.append(
                    [
                        key,
                        seed,
                        name,
                        tag,
                        valid.sum(),
                        score(a),
                        score(b),
                        score(inc),
                        score(a - dy),
                        score(dy),
                        np.nanmean(a * a),
                        np.nanmean(inc * inc),
                        2 * np.nanmean(a * inc),
                        np.nanmean(b * b),
                    ]
                )
df = pd.DataFrame(
    rows,
    columns="layout seed arm group n h0 h6 increment persistence observed_change initial_mse increment_mse cross final_mse".split(),
)
assert np.allclose(df.initial_mse + df.increment_mse + df.cross, df.final_mse)
df.to_csv(out / "paired.csv", index=False)
df["density"] = df.layout.str[-3:]
s = df.groupby(["density", "group", "arm"]).mean(numeric_only=True).drop(columns="seed")
s.to_csv(out / "summary.csv")

m = pd.DataFrame(
    mix,
    columns=["layout", "density", "orientation", "mode", *[f"h{k}" for k in range(7)]],
)
m["forecast"] = m[[f"h{k}" for k in range(1, 7)]].mean(axis=1)
m.to_csv(out / "mix.csv", index=False)
print(m.groupby(["density", "mode"])[["h0", "forecast", "h6"]].mean().round(4))
a = df.pivot(index=["density", "group", "seed", "layout"], columns="arm", values="h6")
print((a.tcn_fixed - a.joint).groupby(level=[0, 1, 2]).mean().unstack().round(3))

# Paired bootstrap over contiguous blocks of four ordered origins.
assert np.all(np.diff(orig) > 0)
rng = np.random.default_rng(1215)
w = np.vstack([np.ones(45), rng.multinomial(45, np.ones(45) / 45, size=1000)])


def boot(e):
    v = e[:, 1::3, :, :, 1:]

    def aggregate(a):
        blocks = a.transpose(2, 0, 1, 3, 4).reshape(45, 4, -1).sum(1)
        return (w @ blocks).reshape(len(w), len(e), 3, 223, 6)

    n = aggregate(np.isfinite(v))
    sq = aggregate(np.nan_to_num(v) ** 2)
    return np.nanmean(np.sqrt(sq / np.where(n > 0, n, np.nan)), axis=3).mean((1, 2))


j = errors["joint"]
dual = boot(j.mean(0, keepdims=True))
table = []
for name, e in [
    ("single", j),
    ("space2", errors["space"].mean(0, keepdims=True)),
    ("mixed", (j + errors["tcn_fixed"][::-1]) / 2),
]:
    delta = dual - boot(e)
    for h, x in [("F6", delta[:, -1]), ("F1-6", delta.mean(1))]:
        table.append([name, h, x[0], *np.quantile(x[1:], [0.025, 0.975])])
ci = pd.DataFrame(
    table, columns=["reference", "metric", "joint2_minus_ref", "lo", "hi"]
)
print(ci)
ci.to_csv(out / "intervals.csv", index=False)
