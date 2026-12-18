"""CPU replay adapter. Only paired prediction differences and spread enter the gate."""

from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist

here = Path(__file__).resolve().parent
prev = here.parent / "20261218_covariance"
root = Path("artifacts/ground_field_v2")
out = root / "v51_integrated"
out.mkdir(exist_ok=True)
data = root / "data_v1"
cache = root / "covariance_2019"
geo = np.load(data / "geometry.npz")
cfg = json.loads((root / "tongji_v3/formal_01/contract.json").read_bytes())
sp = cfg["split"]
fit = np.array(sp["fit"])
cal = np.array(sp["calibration"])
groups = geo["train_groups"]
site = (
    pd.read_csv(data / "split.csv", dtype={"station": str})
    .set_index("station")
    .physical_group
)
assert not set(groups[cal]) & set(groups[fit])
assert not set(groups[cal]) & set(site.loc[geo["dev_ids"]])
assert not set(groups[fit]) & set(site.loc[geo["dev_ids"]])
train = np.load(data / "train.npy", mmap_mode="r")
t0 = int(np.load(data / "hours.npy")[0])
archive = pd.read_csv(here.parent / "20261217_v49_field_memory/archive.csv").set_index(
    ["seed", "layout"]
)
hashes = {
    row.file: row.sha
    for f in ("gain_sources", "window_sources")
    for row in pd.read_csv(prev / (f + ".csv")).itertuples()
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(p):
    assert sha(p) == hashes[p.name]
    return np.load(p)


def layout(key, p):
    units, inv, counts = np.unique(groups[fit], return_inverse=True, return_counts=True)
    perm = np.random.default_rng(key).permutation(len(units))
    ids = fit[
        np.isin(
            inv.ravel(),
            perm[: 1 + counts[perm].cumsum().searchsorted(round(len(fit) * p / 10))],
        )
    ]
    if p <= 4:
        assert ids.tolist() == sp["layouts"][f"{key}_0.{p}"]
    return ids


def geometry(x):
    return x[:, :3].astype(float) * [1000, 1000, 3000]


def spatial(q, r):
    d = cdist(q[:, :2], r[:, :2])
    z = np.abs(q[:, 2, None] - r[:, 2])
    idx = d.argmin(1)
    return [
        np.log1p(d.min(1) / 30),
        np.log1p(z[np.arange(len(q)), idx] / 300),
        np.log1p((d < 100).sum(1)) / 3,
        np.log1p((d + z * 0.08).min(1) / 30),
    ]


def flow(q, r, ids, ends):
    # Brightness constancy on 3h ZWD increments. Derivatives of normalized
    # Gaussian interpolation. One translation per issue from ridge least squares.
    xx = q[:, None, :2] - r[None, :, :2]
    W = np.exp(
        -0.5
        * (np.sum(xx**2, -1) / 100**2 + ((q[:, None, 2] - r[None, :, 2]) / 1200) ** 2)
    )
    z = train[
        ends[:, None, None] - t0 - np.array([0, 3, 6])[None, :, None], ids, 0
    ].astype(float)
    ok = np.isfinite(z).all(1)
    a, b, c = np.nan_to_num(z).transpose(1, 0, 2)
    dz = (a - c) * 0.5
    dt = (a - 2 * b + c) / 3
    den = (ok @ W.T).clip(1e-9)
    mean = lambda x: ((x * ok) @ W.T) / den
    y = mean(dt)
    grad = []
    for j in [0, 1]:
        dw = -W * xx[:, :, j] / 100**2
        grad.append(((dz * ok) @ dw.T - mean(dz) * (ok @ dw.T)) / den)
    A = np.stack(grad, -1) * (den > 0.1)[..., None]
    At = A.transpose(0, 2, 1)
    vel = -np.linalg.solve(At @ A + 0.02 * np.eye(2), At @ y[..., None])[..., 0]
    return vel / np.maximum(1, np.linalg.norm(vel, axis=1, keepdims=True) / 80)


cases = [(1, 2), (2, 4), (4, 8), (6, 8)]


def features_for(delta, local, u, v, w, features):
    x = np.stack(
        np.broadcast_arrays(
            np.arange(7) / 6,
            float(w > 0),
            u / 15,
            v / 15,
            1 - (v / u) ** 2,
            np.abs(delta - local) / 10,
            np.abs(local) / 10,
            np.abs(delta) / 10,
            *[f[None, :, None] for f in features],
        ),
        -1,
    )
    return x.astype("f")


def records(fitting):
    for a, b in cases:
        for seed in (17, 42):
            for k in [20261210, 20261211, 20261212]:
                key = f"{k}_0.{a}"
                stem = f"{seed}_{key}"
                ids = layout(k, a)
                new = np.setdiff1d(layout(k, b), ids)
                q = geometry(geo["train"][cal] if fitting else geo["dev"])
                r = geometry(geo["train"][ids])
                g = geometry(geo["train"][new])
                features = [q[:, 2] / 2000, *spatial(q, r), *spatial(q, g)]

                def load(tag):
                    name = f"{a}_{b}_{tag}_"
                    if fitting:
                        return checked(cache / f"gain_{name}{stem}.npz")
                    if name == "4_8_cold_":
                        name = ""
                    return checked(cache / f"arrive_{name}{stem}.npz")

                with load("cold") as z:
                    P, L, D = [
                        z[x].astype(float) for x in ["old", "localized", "direct"]
                    ]
                with load("warm") as z:
                    warm = z["direct"].astype(float)
                if fitting:
                    src = root / "v49_memory/archive" / f"{stem}_1.npz"
                    assert sha(src) == archive.loc[(seed, key), "fit_sha"]
                    ends = np.load(src)["ends"][::4]
                    assert ends.min() >= t0 + 6 and ends.max() + 6 < 429528
                    vel = flow(q, r, ids, ends)
                else:
                    ends = np.array(cfg["origins"])
                    assert ends.min() >= 429528 and ends.max() + 6 < 438288
                    vel = None
                assert len(ends) == len(D)
                for w in ([0, 336] if fitting else [0, 6, 336]):
                    if w == 6:
                        with checked(
                            cache / "windows" / f"{a}_{b}_{w}_{stem}.npz"
                        ) as z:
                            d = z["e"][..., 0].astype(float)
                    else:
                        d = (warm if w else D)[..., 0]
                    p = P[..., 0]
                    l = L[..., 0]
                    assert np.array_equal(
                        np.isfinite(p), np.isfinite(l)
                    ) and np.array_equal(np.isfinite(p), np.isfinite(d))
                    # Stored errors are prediction minus the same label. Difference cancels it.
                    delta = np.nan_to_num(d - p)
                    local = np.nan_to_num(l - p)
                    u = P[..., 1]
                    v = L[..., 1]
                    assert (u > 0).all() and (v > 0).all()
                    x = features_for(delta, local, u, v, w, features)
                    yield (a, b, w, seed, k), x.astype("f"), np.stack(
                        [delta, local, p], -1
                    ).astype("f"), vel


if __name__ == "__main__":
    z = list(records(True))
    print(
        len(z),
        z[0][1].shape,
        np.percentile(
            np.linalg.norm(np.concatenate([i[3] for i in z]), axis=1), [5, 50, 95]
        ),
    )
