"""Assess marginal scale calibration with held-out internal stations."""

import numpy as np, pandas as pd
from metrics import here, out
from scipy.special import erf

cache = out / "archive"
rows = []
for seed in [17, 42]:
    errors = np.load(cache / f"current_{seed}.npy")
    for i, pct in enumerate([10, 20, 40, 60, 80]):
        keys = [f"{k}_{pct/100}" for k in [20261210, 20261211, 20261212]]
        train = []
        for key in keys:
            z = np.load(cache / f"{seed}_{key}_1.npz")
            train.append(abs(z["errors"]) / z["data"][:, :, 0, 7:14])
        scale = np.nanquantile(np.stack(train), 0.9, axis=(0, 1, 2)) / 1.644854
        assert np.isfinite(scale).all()
        dev = [np.load(cache / f"{seed}_{k}_0.npz") for k in keys]
        s = np.stack([a["data"][:, :, 0, 7:14] for a in dev])
        base = np.stack([a["errors"] for a in dev])
        for method, e, sigma in [
            ("raw", base, s),
            ("means_sd", np.load(cache / f"scales_{seed}.npy")[i::5], s),
            ("scale", base, s * scale),
            ("linear", errors[i::5], s),
            ("both", errors[i::5], s * scale),
        ]:
            for h in range(7):
                m = np.isfinite(e[..., h])
                a = e[..., h][m]
                u = sigma[..., h][m]
                x = a / u
                crps = a * erf(x / np.sqrt(2)) + u * (
                    np.sqrt(2 / np.pi) * np.exp(-0.5 * x * x) - 1 / np.sqrt(np.pi)
                )
                rows.append(
                    [
                        method,
                        seed,
                        pct,
                        h,
                        len(a),
                        scale[h],
                        crps.mean(),
                        np.mean(abs(x) <= 1.644854),
                        np.mean(3.289708 * u),
                    ]
                )
df = pd.DataFrame(
    rows,
    columns="method seed percent lead n estimated_multiplier crps coverage width".split(),
)
df.to_csv(here / "calibration.csv", index=False, float_format="%.7f")
print(
    df[df.lead.isin([0, 6])]
    .groupby(["method", "lead"])[["crps", "coverage", "width"]]
    .mean()
)
