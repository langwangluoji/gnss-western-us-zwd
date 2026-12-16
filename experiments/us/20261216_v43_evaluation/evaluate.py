"""Stratified marginal scores, temporal joint coverage and network pair scores."""

from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
from scipy.special import ndtr, ndtri
from scipy.spatial.distance import cdist

here = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
data = root / "data_v1"
out = root / "v43_evaluation"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


lock = json.loads((here / "candidates.json").read_text())
cfg = root / "tongji_v3/formal_01/contract.json"
assert sha(cfg) == lock["origins_sha256"]
sp = json.loads(cfg.read_text())["split"]
geom = np.load(data / "geometry.npz")
ids = geom["dev_ids"]


def meta(p):
    d = pd.read_csv(p)
    return d[d.role == "dev"].set_index("station").loc[ids]


m = meta(data / "split.csv")
dem = meta(root / "dem_v1/station_terrain.csv")
assert len(m) == len(dem) == 223
ref = np.load(root / "v40_evolution/blind_17/errors.npz")
orig = ref["origins"]
month = orig.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
hours = np.load(data / "hours.npy")
assert orig.min() >= 429528 and orig.max() + 6 <= hours[-1] < 438288
i = orig - hours[0]
z = np.load(data / "dev.npy", mmap_mode="r")[:, :, 0]
past = np.isfinite(z[i[:, None] - np.arange(1, 169)])
age = np.where(past.any(1), past.argmax(1) + 1, 169)
near = []
dh = []
for layout in ref["layouts"]:
    g = geom["train"][sp["layouts"][str(layout)]]
    dist = cdist(geom["dev"][:, :2], g[:, :2]) * 1000
    near.append(dist.min(1))
    dh.append(abs(geom["dev"][:, 2] - g[dist.argmin(1), 2]) * 3000)
near = np.array(near)[:, None, :]
dh = np.array(dh)[:, None, :]
groups = {
    "all": True,
    "age1": age == 1,
    "stale": (age > 1) & (age <= 168),
    "absent": age == 169,
}
for j, k in enumerate(["DJF", "MAM", "JJA", "SON"]):
    groups[k] = (month % 12 // 3 == j)[:, None]
for key, x, t in [
    ("height", m.height.values, 1000),
    ("coast", m.coast_km.values, 50),
    ("nearest", near, 50),
    ("dh", dh, 500),
    ("relief", dem.relief_5.values, 100),
    ("slope", np.hypot(dem.east_5, dem.north_5).values, 0.05),
]:
    ok = np.isfinite(x)
    if key in ["relief", "slope"]:
        ok &= dem.fraction_5.values >= 0.5
    groups[key + "_low"] = ok & (x < t)
    groups[key + "_high"] = ok & (x >= t)
    if not ok.all():
        groups[key + "_unknown"] = ~ok
audit = {x["model"]: x for x in json.loads((here / "audit.json").read_text())}
rows = []
pairs = []
blocks = {}
draw = np.random.default_rng(17042).multinomial(18, [1 / 18] * 18, 2000)
for run in lock["runs"]:
    arm, seed = run["arm"], int(run["seed"])
    name = f"{arm}_{seed}"
    p = out / name
    f = root / "v40_evolution" / name / "errors.npz"
    assert (
        sha(f) == run["error_sha256"]
        and sha(p / "scale.npy") == audit[name]["scale_sha256"]
        and sha(p / "by_origin.csv") == audit[name]["probability_sha256"]
    )
    e = np.load(f)["errors"].astype(float)
    a = np.load(p / "scale.npy").astype(float)
    s = a[..., :7]
    rho = a[..., 7]
    q = e / s
    radius = (q[..., 0] ** 2 + q[..., 6] ** 2 - 2 * rho * q[..., 0] * q[..., 6]) / (
        1 - rho**2
    )
    prob = pd.read_csv(p / "by_origin.csv")
    for j, density in enumerate([10, 20, 40]):
        sl = slice(j, None, 3)
        names = ref["layouts"][sl]
        assert all(x.endswith(str(density / 100)) for x in names)
        joint = (
            prob[prob.layout.isin(names) & prob.metric.str.endswith("_full")]
            .groupby("metric")
            .sum(numeric_only=True)
        )
        for tag, r in joint.iterrows():
            pairs.append(
                [
                    arm,
                    seed,
                    density,
                    tag,
                    int(r["count"]),
                    *[
                        r[k] / r["count"]
                        for k in [
                            "nll",
                            "crps",
                            "coverage90",
                            "ellipse95_or_width",
                            "area",
                        ]
                    ],
                ]
            )
        for k, mask in groups.items():
            b = np.broadcast_to(mask, radius.shape)[sl]
            jointmask = b & np.isfinite(radius[sl])
            ellipse = (
                (radius[sl][jointmask] <= 5.991465).mean()
                if jointmask.any()
                else np.nan
            )
            for h in range(7):
                y = e[sl, ..., h]
                valid = b & np.isfinite(y)
                if not valid.any():
                    continue
                count = valid.sum(1)
                rm = np.sqrt(
                    np.where(valid, y * y, 0).sum(1) / np.where(count, count, np.nan)
                )
                rm = np.mean([np.nanmean(r) for r in rm if np.isfinite(r).any()])
                if h == 6:
                    hit = valid & (abs(q[sl, ..., 6]) <= ndtri(0.95))

                    def pool(mask):
                        return mask.sum((0, 2)).reshape(18, 10).sum(1)

                    den = draw @ pool(valid)
                    x = np.divide(
                        draw @ pool(hit),
                        den,
                        out=np.full(len(draw), np.nan),
                        where=den > 0,
                    )
                    blocks.setdefault((arm, density, k), []).append(
                        (valid.any(0).sum(), x)
                    )
                u = s[sl, ..., h][valid]
                err = y[valid]
                t = err / u
                crps = err * (2 * ndtr(t) - 1) + u * (
                    np.sqrt(2 / np.pi) * np.exp(-t * t / 2) - 1 / np.sqrt(np.pi)
                )
                nll = 0.5 * t * t + np.log(u) + 0.5 * np.log(2 * np.pi)
                rows.append(
                    [
                        arm,
                        seed,
                        density,
                        k,
                        h,
                        valid.sum(),
                        valid.any((0, 1)).sum(),
                        rm,
                        err.mean(),
                        abs(err).mean(),
                        np.quantile(abs(err), 0.95),
                        crps.mean(),
                        nll.mean(),
                        *[
                            (abs(t) <= ndtri((1 + c) / 2)).mean()
                            for c in [0.5, 0.8, 0.9, 0.95]
                        ],
                        3.289708 * u.mean(),
                        jointmask.sum(),
                        ellipse,
                    ]
                )
    print(name, flush=True)


def save(rows, header, keys, file):
    d = pd.DataFrame(rows, columns=header.split())
    assert (d.groupby(keys).size() == 2).all()
    a = d.drop(columns="seed").groupby(keys).mean().reset_index()
    a["seed"] = "avg"
    pd.concat([d, a], ignore_index=True).to_csv(
        here / file, index=False, float_format="%.7f"
    )
    return a


a = save(
    rows,
    "model seed density group lead n stations rmse bias mae p95_abs crps nll cov50 cov80 cov90 cov95 width90 n06 ellipse95_06",
    ["model", "density", "group", "lead"],
    "scores.csv",
)
b = save(
    pairs,
    "model seed density metric n nll crps cov90 ellipse95 area",
    ["model", "density", "metric"],
    "joint.csv",
)
old = pd.read_csv(here.parent / "20261216_v40_evolution/probability.csv")
for r in a[a.group == "all"].itertuples():
    if r.lead not in [0, 6]:
        continue
    x = old[
        (old.model == r.model)
        & (old.percent == r.density)
        & (old.metric == "marginal" + str(r.lead))
        & (old.seed == "avg")
    ].iloc[0]
    np.testing.assert_allclose(
        [r.rmse, r.crps, r.cov90, r.width90],
        [x["h" + str(r.lead)], x.crps, x.coverage90, x.ellipse95_or_width],
        atol=2e-5,
    )
    j = b[
        (b.model == r.model) & (b.density == r.density) & (b.metric == "time_full")
    ].iloc[0]
    np.testing.assert_allclose(r.ellipse95_06, j.ellipse95, atol=2e-5)
print("verified", len(a), len(b))


bounds = []
for (arm, density, k), v in blocks.items():
    assert len(v) == 2 and v[0][0] == v[1][0]
    x = (v[0][1] + v[1][1]) / 2
    lo, hi = np.nanquantile(x, [0.025, 0.975])
    bounds.append([arm, density, k, v[0][0], lo, hi, np.isfinite(x).sum()])
pd.DataFrame(
    bounds,
    columns="model density group unique_station_origins lower upper valid_draws".split(),
).to_csv(here / "coverage6.csv", index=False, float_format="%.7f")
