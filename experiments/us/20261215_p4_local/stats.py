from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
df = pd.read_csv(out / "scores.csv")
s = df.groupby(["method", "h"]).rmse.mean().unstack()
print(s.round(4))
assert len(df) == 14 * 6 * 7
prev = pd.read_csv(out.parent / "20261215_e24_assim/scores.csv").query(
    "task=='neighbor'"
)
for a, b in [("raw_1_0_0", "all"), ("prior", "prior"), ("idw4", "idw4")]:
    np.testing.assert_allclose(
        s.loc[a], prev[prev.method == b].groupby("h").rmse.mean(), atol=0.001
    )
f = np.load("artifacts/ground_field_v2/assim_1215/p4_errors.npz")
w = np.vstack(
    [
        np.ones(45),
        np.random.default_rng(1215).multinomial(45, np.ones(45) / 45, size=1000),
    ]
)


def sums(x):
    return (w @ x.transpose(1, 0, 2, 3).reshape(45, 4, -1).sum(1)).reshape(
        len(w), 6, 223, 7
    )


n = sums(np.isfinite(f["prior"]))
b = {}
for k in f.files:
    x = f[k]
    assert np.array_equal(np.isfinite(x), np.isfinite(f["prior"]))
    macro = np.nanmean(
        np.sqrt(sums(np.nan_to_num(x) ** 2) / np.where(n > 0, n, np.nan)), 2
    )
    np.testing.assert_allclose(macro[0].mean(0), s.loc[k])
    b[k] = np.stack(
        [macro[:, :, 0], macro[:, :, 1], macro[:, :, 1:].mean(2), macro[:, :, -1]],
        axis=2,
    )
rows = []
full = "gauss_150_9_0.5"
for a, refs in [
    (full, ["idw4", "prior", "raw_1_0_0", "gauss_150_9_0", "gauss_150_9_1"]),
    ("blend4", ["idw4", "prior", "learned4", "distance4", full]),
]:
    for r in refs:
        for tag, delta in zip(
            ["h0", "F1", "F1-6", "F6"], (b[a] - b[r]).transpose(2, 0, 1)
        ):
            v = delta.mean(1)
            rows.append(
                [
                    a,
                    r,
                    tag,
                    v[0],
                    *np.quantile(v[1:], [0.025, 0.975]),
                    *delta[0].reshape(2, 3).mean(1),
                    int((delta[0] < 0).sum()),
                ]
            )
ci = pd.DataFrame(
    rows, columns="method ref lead delta lo hi seed17 seed42 wins".split()
)
ci.to_csv(out / "intervals.csv", index=False)
print(ci.query("ref=='idw4' or lead=='F1-6'").round(4).to_string(index=False))
cal = np.load("artifacts/ground_field_v2/assim_1215/p4_control_cal.npz")
params = []
for method in ["idw4", "blend4", "learned4", "distance4"]:
    # Each seed uses its own first 60 calibration origins only.
    y = cal["prior"].reshape(2, 3, 90, 120, 7)[:, :, :60]
    x = y - cal[method].reshape(2, 3, 90, 120, 7)[:, :, :60]
    beta = np.nansum(x * y, (1, 2, 3)) / np.nansum(x * x, (1, 2, 3))
    sigma = np.sqrt(np.nanmean((y - beta[:, None, None, None, :] * x) ** 2, (1, 2, 3)))
    e = f["prior"] - np.repeat(beta, 3, 0)[:, None, None, :] * (f["prior"] - f[method])
    for j, seed in enumerate([17, 42]):
        for h in range(7):
            params.append([method, seed, h, beta[j, h], sigma[j, h]])
    macro = np.nanmean(
        np.sqrt(sums(np.nan_to_num(e) ** 2) / np.where(n > 0, n, np.nan)), 2
    )
    b[method + "cal"] = np.stack(
        [macro[:, :, 0], macro[:, :, 1], macro[:, :, 1:].mean(2), macro[:, :, -1]],
        axis=2,
    )
    print(method, b[method + "cal"][0].mean(0))
pd.DataFrame(
    params, columns=["method", "seed", "h", "gain_multiplier", "residual_sd"]
).to_csv(out / "coefficients.csv", index=False)
res = []
for a, r in [
    ("blend4cal", "idw4cal"),
    ("blend4", "idw4cal"),
    ("blend4cal", "distance4cal"),
    ("blend4cal", "learned4cal"),
]:
    for tag, x in zip(["h0", "F1", "F1-6", "F6"], (b[a] - b[r]).transpose(2, 0, 1)):
        v = x.mean(1)
        res.append(
            [
                a,
                r,
                tag,
                b[a][0].mean(0)[["h0", "F1", "F1-6", "F6"].index(tag)],
                b[r][0].mean(0)[["h0", "F1", "F1-6", "F6"].index(tag)],
                v[0],
                *np.quantile(v[1:], [0.025, 0.975]),
                *x[0].reshape(2, 3).mean(1),
            ]
        )
tab = pd.DataFrame(
    res,
    columns="method reference lead rmse reference_rmse delta lo hi seed17 seed42".split(),
)
tab.to_csv(out / "controls.csv", index=False)
print(tab.round(4).to_string(index=False))
