from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
cache = Path("artifacts/ground_field_v2/assim_1215")
w = np.vstack(
    [
        np.ones(45),
        np.random.default_rng(1215).multinomial(45, np.ones(45) / 45, size=1000),
    ]
)


def agg(a):
    return (
        w @ a.reshape(6, 180, -1, 7).transpose(1, 0, 2, 3).reshape(45, 4, -1).sum(1)
    ).reshape(len(w), 6, -1, 7)


def pack(a):
    return np.stack([a[:, :, 0], a[:, :, 1], a[:, :, 1:].mean(2), a[:, :, 6]], -1)


metric = {}
with np.load(cache / "p45parts.npz") as f:
    for key in f.files:
        if key != "n":
            metric["state_sd" if key == "state" else key] = pack(
                (agg(f[key]) / agg(f["n"])).squeeze(2)
            )
df = pd.read_csv(out / "scores.csv")
with np.load(cache / "p45.npz") as f:
    n = agg(np.isfinite(f["idw"]))
    for key in f.files:
        a = f[key]
        assert np.array_equal(np.isfinite(a), np.isfinite(f["idw"]))
        macro = np.nanmean(
            np.sqrt(agg(np.nan_to_num(a) ** 2) / np.where(n, n, np.nan)), 2
        )
        np.testing.assert_allclose(
            macro[0].mean(0),
            df.query("split=='dev' and dynamic_sd==False and arm==@key")
            .groupby("h")
            .rmse.mean(),
        )
        metric[key] = pack(macro)
rows = []
for a, refs in [
    ("state", ["idw", "blend", "geometry", "edges_state"]),
    ("full", ["fixed", "state_sd", "prior_sd", "geo", "innovation"]),
]:
    for ref in refs:
        for h, d in zip(
            ["h0", "F1", "F1-6", "F6"], (metric[a] - metric[ref]).transpose(2, 0, 1)
        ):
            y = d.mean(1)
            rows.append(
                [
                    "CRPS" if a == "full" else "RMSE",
                    a,
                    ref,
                    h,
                    y[0],
                    *np.quantile(y[1:], [0.025, 0.975]),
                    *d[0].reshape(2, 3).mean(1),
                    int((d[0] < 0).sum()),
                ]
            )
ci = pd.DataFrame(
    rows, columns="metric arm ref lead delta lo hi seed17 seed42 wins".split()
)
ci.to_csv(out / "intervals.csv", index=False)
print(
    ci.query("lead=='F1-6' or ref=='fixed' or ref=='blend'")
    .round(4)
    .to_string(index=False)
)
