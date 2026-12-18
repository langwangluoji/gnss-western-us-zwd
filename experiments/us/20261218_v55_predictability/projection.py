"""Retrospective linear projection of forecast errors onto reconstruction errors.
The realized error is available for diagnostics only, never for prediction.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

dest = Path(__file__).resolve().parent
sys.path.insert(0, str(dest.parent / "20261218_v54_anomaly"))
from signals import keys, read

if __name__ == "__main__":
    scores = pd.read_csv(dest.parent / "20261218_v53_eulag/scores.csv")
    rows = []
    for seed in (17, 42):
        for key in keys:
            density = int(key[-1]) * 10
            original = scores.query(
                "arm=='base' and seed==@seed and layout==@key"
            ).iloc[0]

            def get(part):
                return read(seed, key, part)[-1].astype(float)

            train, dev = get("all"), get("dev")
            for h in range(7):

                def pair(e):
                    m = np.isfinite(e[..., 0]) & np.isfinite(e[..., h])
                    return e[..., 0][m], e[..., h][m]

                a, b = pair(train)
                x, y = pair(dev)
                beta = (a * b).sum() / (a * a).sum()
                residual = y - beta * x
                mse = lambda z: np.mean(z * z)
                change = y - x
                cross = 2 * np.mean(x * change)
                np.testing.assert_allclose(mse(y), mse(x) + mse(change) + cross)
                z = dev[..., h]
                ok = np.isfinite(z).any(0)
                macro = np.sqrt(np.nanmean(z[:, ok] ** 2, axis=0)).mean()
                assert abs(macro - original[f"h{h}"]) < 1e-5 and ok.sum() == 211
                rows.append(
                    [
                        seed,
                        key,
                        density,
                        h,
                        macro,
                        len(x),
                        beta,
                        mse(x),
                        mse(y),
                        mse(change),
                        cross,
                        mse(residual),
                        1 - mse(residual) / mse(y),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns="seed layout density lead station_rmse paired_n beta start_mse future_mse change_mse cross residual_mse projected_fraction".split(),
    )
    df.to_csv(dest / "projection.csv", index=False)
    out = (
        scores.query("arm in ['base','continue']")
        .groupby(["arm", "density"])[["h0", "h1", "h6", "future"]]
        .mean()
    )
    out.to_csv(dest / "coverage.csv")
    print(out.groupby(level=0).mean())
    print(
        df.groupby(["density", "lead"])[["beta", "projected_fraction"]]
        .mean()
        .query("lead in [1,3,6]")
    )
    print(df.groupby("lead").projected_fraction.mean())
