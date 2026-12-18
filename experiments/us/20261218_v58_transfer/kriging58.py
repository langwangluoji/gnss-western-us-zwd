from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.spatial.distance import cdist

here = Path(__file__).parent
root = Path("artifacts/ground_field_v2")
out = root / "v58_transfer"
data = root / "data_v1"
cfg = json.loads((root / "tongji_v3/formal_01/contract.json").read_bytes())
sp = cfg["split"]
keys = [k for k in sp["layouts"] if k.endswith(".2")]
geom = np.load(data / "geometry.npz")


def predict(key, role, radius, nugget):
    ids = sp["layouts"][key]
    assert set(ids) <= set(sp["fit"])
    g = geom["train"][ids].astype(float)
    q = geom[role].astype(float)
    dev = role == "dev"
    src = data if dev else root / "data_terminal_2020_zeroretrain"
    days = np.arange(366)
    times = np.array(cfg["origins"]) if dev else 438288 + 24 * days + days % 24
    v = np.load(src / "train.npy", mmap_mode="r")[
        times - np.load(src / "hours.npy")[0]
    ][:, ids, 0]
    d = cdist(q[:, :2], g[:, :2]) * 1000
    source = cdist(g[:, :2], g[:, :2]) * 1000
    pred = []
    for tick in v:
        ok = np.isfinite(tick)
        idx = np.where(ok)[0][d[:, ok].argsort(1)[:, :24]]
        n = idx.shape[1]
        assert n >= 3
        mat = (
            np.exp(-source[idx[:, :, None], idx[:, None, :]] / radius)
            + np.eye(n) * nugget
        )
        cov = np.exp(-np.take_along_axis(d, idx, 1) / radius)
        sol = np.linalg.solve(mat, np.stack([cov, np.ones_like(cov)], -1))
        a, b = sol[..., 0], sol[..., 1]
        w = a + b * (1 - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True)
        np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
        scale = np.exp(np.clip((g[idx, 2] - q[:, 2, None]) * 3000 / 2200, -1, 1))
        pred.append((w * tick[idx] * scale).sum(1))
    return np.array(pred)


if __name__ == "__main__":
    y = np.load(data / "dev.npy", mmap_mode="r")[
        np.array(cfg["origins"]) - np.load(data / "hours.npy")[0], :, 0
    ]
    rows = []
    for radius in (40, 100, 250):
        for nugget in (0.01, 0.1):
            for k in keys:
                e = predict(k, "dev", radius, nugget) - y
                e = e[:, np.isfinite(y).any(0)]
                rows.append(
                    [radius, nugget, k, np.nanmean(np.sqrt(np.nanmean(e**2, 0)))]
                )
    df = pd.DataFrame(rows, columns="range_km nugget layout rmse".split())
    df.to_csv(here / "kriging_dev.csv", index=False)
    r, n = df.groupby(["range_km", "nugget"]).rmse.mean().idxmin()
    print(r, n)
    for k in keys:
        z = predict(k, "test", r, n)
        np.save(out / f"kriging_0_{k}.npy", np.repeat(z[..., None], 7, axis=-1))
