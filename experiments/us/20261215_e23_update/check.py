"""2019 known-station replay only. No test data, weight fitting or ensemble."""

from pathlib import Path
import numpy as np
import pandas as pd

r = Path("artifacts/ground_field_v2")
z = np.load(r / "data_v1/dev.npy", mmap_mode="r")[:, :, 0]
hours = np.load(r / "data_v1/hours.npy")
rows = []
for seed in (17, 42):
    f = np.load(r / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz")
    t = f["origins"] - hours[0]
    assert np.all(np.diff(hours) == 1) and hours[t[0]] >= np.datetime64(
        "2019-01-01", "h"
    ).astype(int)
    assert hours[t.max() + 6] < np.datetime64("2020-01-01", "h").astype(int)
    assert all(k.endswith("_0.2") for k in f["layouts"][1::3])
    e = f["errors"][1::3].astype(float)
    y = z[t[:, None] + np.arange(7), :].transpose(0, 2, 1)
    valid = np.isfinite(y).all(-1) & np.isfinite(z[t - 1])
    assert valid.sum() == 32177 and np.isfinite(e[:, valid]).all()
    for method, a in dict(
        joint=e,
        previous=z[t - 1, :, None] - y,
        current=y[:, :, :1] - y,
        full=e - e[..., :1],
        decay=e - e[..., :1] * 2.0 ** (-np.arange(7) / 2),
    ).items():
        x = np.where(valid[None, :, :, None], a, np.nan)
        n = np.isfinite(x).sum(1)
        score = np.nanmean(
            np.sqrt(np.nansum(x * x, 1) / np.where(n, n, np.nan)), (0, 1)
        )
        rows.append([seed, method, *score[1:]])
df = pd.DataFrame(rows, columns=["seed", "method", *[f"F{i}" for i in range(1, 7)]])
print(df.groupby("method").mean().round(4))
df.to_csv(Path(__file__).with_name("scores.csv"), index=False)
