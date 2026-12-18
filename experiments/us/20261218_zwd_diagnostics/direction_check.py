"""Robustness of directional lag asymmetry in the independent station groups."""

from structure import moments, save, z, coords, group, geom, hours, joint
from inputs import cal
import numpy as np, pandas as pd

rows = []


def study(tag, arr, xy, labels, dates):
    i, j = np.where(np.triu(labels[:, None] != labels[None], 1))
    delta = xy[j] - xy[i]
    r = np.linalg.norm(delta, axis=1)
    # Center increments by station and hour within calendar month. Retrospective only.
    values = arr[6:] - arr[:-6]
    dates = dates[6:]
    for remove in [False, True]:
        x = values.copy()
        if remove:
            codes = dates.month * 24 + dates.hour
            for code in np.unique(codes):
                mask = codes == code
                x[mask] -= np.nanmean(x[mask], axis=0)
        for quarter in ([0, 1, 2, 3, 4] if remove else [0]):
            for lag in [3, 6]:
                ok = (
                    (dates[lag:].quarter == quarter) & (dates[:-lag].quarter == quarter)
                    if quarter
                    else np.ones(len(dates) - lag, bool)
                )
                n, c, *_ = moments(x[:-lag][ok], x[lag:][ok])
                for k in [0, 1]:
                    mask = (
                        (r >= 100)
                        & (r < 200)
                        & (abs(delta[:, k]) > abs(delta[:, 1 - k]))
                    )
                    ii = np.where(delta[:, k] > 0, i, j)[mask]
                    jj = np.where(delta[:, k] > 0, j, i)[mask]
                    keep = (n[ii, jj] >= ok.sum() * 0.46) & (
                        n[jj, ii] >= ok.sum() * 0.46
                    )
                    f = c[ii, jj][keep]
                    b = c[jj, ii][keep]
                    rows.append(
                        [
                            tag,
                            remove,
                            quarter,
                            lag,
                            k,
                            len(f),
                            f.mean(),
                            b.mean(),
                            np.mean(f - b),
                            np.mean(f > b),
                        ]
                    )


if __name__ == "__main__":
    dates = pd.to_datetime(hours, unit="h")
    for year in range(2016, 2020):
        selection = dates.year == year
        if year == 2019:
            study(year, z[selection], coords, group, dates[selection])
        else:
            a = np.load(joint.root / "data_v1/train.npy", mmap_mode="r")[
                selection, :, 0
            ][:, cal].astype(float)
            study(
                year,
                a,
                geom["train"][cal, :2] * 1000,
                geom["train_groups"][cal],
                dates[selection],
            )
    df = save(
        "direction_check",
        rows,
        "year centered quarter lag axis pairs positive negative diff fraction",
    )
    print(
        df[(df.axis == 0) & df.centered & (df.lag == 3)].round(3).to_string(index=False)
    )
