"""Strictly matched subsets for recent observations, stale records and persistence."""

from report import root, folders, macro, np, save
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore", message="Mean of empty slice")
data = root / "data_v1"
z = np.load(data / "dev.npy", mmap_mode="r")[:, :, 0]
hours = np.load(data / "hours.npy")
ref = np.load(root / "tongji_v3/formal_01/checkpoints/joint_off_mean_17/errors.npz")
idx = ref["origins"] - hours[0]
assert idx.min() >= 168 and idx.max() + 6 < len(hours)
x = z[idx[:, None] - np.arange(1, 169)]
y = z[idx[:, None] + np.arange(7)].transpose(0, 2, 1)
ok = np.isfinite(x)
age = np.where(ok.any(1), ok.argmax(1) + 1, 169)
last = np.take_along_axis(x, (age.clip(max=168) - 1)[:, None, :], 1).squeeze(1)
assert np.array_equal(np.isfinite(y), np.isfinite(ref["errors"][0]))
rows = defaultdict(dict)


def add(arm, seed, e):
    a = e[1::3]
    for k, m in [
        ("all", age <= 169),
        ("available", age < 169),
        ("one_hour", age == 1),
        ("stale", (age > 1) & (age < 169)),
        ("absent", age == 169),
    ]:
        if arm == "persistence" and k in ["all", "absent"]:
            continue
        part = np.where(m[None, :, :, None], a, np.nan)
        r = macro(part)
        n = np.isfinite(part[0, ..., 6]).sum()
        if n:
            rows[(arm, k, n)][seed] = np.r_[
                r, r[1:].mean(), macro(part[..., 6] - part[..., 0])
            ]


add(
    "persistence", "observed", np.broadcast_to(last[..., None] - y, ref["errors"].shape)
)
for marker in folders():
    arm, seed = marker.parent.name.split("_")
    add(arm, seed, np.load(marker.parent / "errors.npz")["errors"])
values = []
for key, dct in rows.items():
    if len(dct) == 2:
        dct["avg"] = np.mean(list(dct.values()), 0)
    for s, x in dct.items():
        values.append([*key, s, *np.round(x, 6)])
save(
    "availability.csv",
    "arm subset valid_h6_per_layout seed h0 h1 h2 h3 h4 h5 h6 mean1_6 delta6",
    values,
)
