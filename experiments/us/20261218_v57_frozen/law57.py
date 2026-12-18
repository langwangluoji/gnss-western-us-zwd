from pathlib import Path
import numpy as np, pandas as pd, json, hashlib
from scipy.optimize import minimize

here = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
cache = root / "v57_frozen"
data = root / "data_v1"
geom = np.load(data / "geometry.npz")
old = root / "v56_transport"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pairs(z, e, role):
    xy = geom[role][:, :2] * 1000
    km = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    i, j = np.where((km > 0) & (km <= 150))
    same = np.arange(len(xy))
    f = z["f"]
    s = z["s"]
    for kind, a, b, h in [
        ("time", same, same, 0),
        ("cross", i, j, 0),
        ("space", i[i < j], j[i < j], 6),
    ]:
        u, v = f[:, a, h // 6], f[:, b, 1]
        rho = (u * v).sum(-1)
        if kind == "time":
            local = lambda x: np.sqrt(np.maximum(0.09, 1 - (x * x).sum(-1)))
            rho += local(u) * local(v) * z["memory"]
        assert np.max(abs(rho)) < 1
        sa, sb = s[:, a, h], s[:, b, 6]
        x, y = e[:, a, h] / sa, e[:, b, 6] / sb
        ok = np.isfinite(x + y)
        yield kind, np.stack([x[ok], y[ok], rho[ok], (sa * sb)[ok]]).astype(float)


def evaluate(values, d, k, alpha):
    x, y, r, s = values
    r = r * alpha
    det = 1 - r * r
    q = (x * x + y * y - 2 * r * x * y) / det / k**2
    log = np.log(2 * np.pi * s * k**2) + 0.5 * np.log(det)
    nll = log + (0.5 * q if not d else (d + 2) / 2 * np.log1p(q / d))
    cut = -2 * np.log(0.05) if not d else d * (0.05 ** (-2 / d) - 1)
    return nll.mean(), (q <= cut).mean(), (np.pi * cut * k**2 * s * np.sqrt(det)).mean()


def fit():
    rng = np.random.default_rng(57)
    sample = []
    files = sorted(old.glob("control_*.npz"))
    assert len(files) == 30
    for p in files:
        z = np.load(p)
        e = np.load(old / ("e_" + p.stem + ".npy"))
        for kind, v in pairs(z, e, "dev"):
            sample.append(v[:, rng.choice(v.shape[1], 1500, replace=False)])
    a = np.concatenate(sample, 1)

    def loss(params):
        return evaluate(a, *params)[0]

    laws = {"normal": [0, 1, 1]}
    for name, bounds in [
        ("student", [(3, 60), (0.6, 1.5), (1, 1)]),
        ("shrink", [(3, 60), (0.6, 1.5), (0, 1)]),
    ]:
        res = minimize(loss, [10, 0.95, 1], bounds=bounds, method="L-BFGS-B")
        assert res.success
        laws[name] = res.x.tolist()
    print(laws)
    (here / "laws.json").write_text(json.dumps(laws, indent=2))


if __name__ == "__main__":
    fit()
