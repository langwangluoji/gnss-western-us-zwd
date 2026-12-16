"""Paired 2019 replay. No training or test observations."""

import csv, sys, hashlib
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
v = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v))
from report import macro, bootstrap, root


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, header, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


data = root / "data_v1"
out = root / "v40_evolution"
runs = read(v / "runs.csv")
assert len(runs) == 22
for r in runs:
    p = out / (r["arm"] + "_" + r["seed"])
    for file, key in [("errors.npz", "error_sha256"), ("final.pt", "final_sha256")]:
        assert hashlib.sha256((p / file).read_bytes()).hexdigest() == r[key]
ref = np.load(out / "blind_17/errors.npz")
orig = ref["origins"]
assert np.all(
    orig.astype("datetime64[h]").astype("datetime64[Y]").astype(str) == "2019"
)
hours = np.load(data / "hours.npy")
i = orig - hours[0]
assert np.all(np.diff(hours) == 1) and i.min() >= 168
z = np.load(data / "dev.npy", mmap_mode="r")[:, :, 0]
past = z[i[:, None] - np.arange(1, 169)]
last = np.take_along_axis(past, np.isfinite(past).argmax(1)[:, None, :], 1)[:, 0]
y = z[i[:, None] + np.arange(7)].transpose(0, 2, 1)
meta = {r["station"]: r for r in read(data / "split.csv") if r["role"] == "dev"}
ids = np.load(data / "geometry.npz")["dev_ids"]
h, c = np.array([[float(meta[s][k]) for s in ids] for k in ["height", "coast_km"]])
assert np.isfinite([h, c]).all()
month = orig.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
groups = {
    "all": True,
    "low": h < 1000,
    "high": h >= 1000,
    "coastal": c < 50,
    "inland": c >= 50,
}
for j, name in enumerate(["DJF", "MAM", "JJA", "SON"]):
    groups[name] = (month % 12 // 3 == j)[:, None]
rows = []
blocks = {}


def load(p):
    with np.load(p) as a:
        for k in ["layouts", "origins"]:
            np.testing.assert_array_equal(a[k], ref[k])
        e = a["errors"]
        assert np.all(np.isfinite(e) == np.isfinite(y)[None])
        return e


for seed in [17, 42]:
    models = {
        a: load(out / f"{a}_{seed}/errors.npz")
        for a in ["blind", "latest", "direct", "robust", "robustphysics"]
    }
    models["v30"] = load(
        root / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz"
    )
    e = models["blind"].astype(float)
    pred = e + y
    keep = last[..., None] - y
    models["hold"] = np.broadcast_to(keep, e.shape)
    models["anchor"] = keep + (pred - pred[..., :1])
    models["half"] = (keep + e) / 2
    common = np.isfinite(models["anchor"])
    for name, a in models.items():
        for scope in ["full", "matched"]:
            if scope == "full" and name in ("anchor", "hold", "half"):
                continue
            b = np.where(common, a, np.nan) if scope == "matched" else a
            if scope == "matched":
                assert np.array_equal(np.isfinite(b), common)
            blocks.setdefault((scope, name), []).append(bootstrap(b[1::3]))
            for j, density in enumerate([10, 20, 40]):
                for group, m in groups.items():
                    if j != 1 and group != "all":
                        continue
                    x = np.where(
                        np.broadcast_to(m, y.shape[:2])[None, :, :, None],
                        b[j::3],
                        np.nan,
                    )
                    valid = np.isfinite(x[0, :, :, 6])
                    r = macro(x)
                    rows.append(
                        [
                            scope,
                            name,
                            seed,
                            density,
                            group,
                            valid.any(0).sum(),
                            valid.sum(),
                            *np.round([r[0], r[1:].mean(), r[6]], 6),
                        ]
                    )
save("groups.csv", "scope model seed density group stations6 n6 h0 mean1_6 h6", rows)
pairs = []
for scope, a, b in [
    ("full", "blind", "v30"),
    ("full", "robustphysics", "latest"),
    ("matched", "robustphysics", "anchor"),
    ("matched", "robustphysics", "hold"),
    ("matched", "robustphysics", "half"),
    ("matched", "robustphysics", "blind"),
]:
    diff = np.mean(blocks[scope, a], 0) - np.mean(blocks[scope, b], 0)
    for j, key in [(1, "mean1_6"), (2, "h6")]:
        pairs.append(
            [
                scope,
                a,
                b,
                key,
                *np.round([diff[0, j], *np.quantile(diff[1:, j], [0.025, 0.975])], 6),
            ]
        )
save("pairs.csv", "scope model ref metric diff lo hi", pairs)
print("Verified", len(runs), "runs", len(rows), "rows")
