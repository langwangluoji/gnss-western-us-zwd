"""Time-block and spatial-block sensitivity, shared weights across layouts and seeds."""

from records import geo as geom, np
from scipy.special import erf
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
rng = np.random.default_rng(317)
draws = rng.multinomial(18, [1 / 18] * 18, 1000)
zone = np.unique(
    np.floor(geom["dev"][:, :2] * 1000 / 150), axis=0, return_inverse=True
)[1].ravel()
n = zone.max() + 1
space = rng.multinomial(n, [1 / n] * n, 1000)[:, zone]


def summarise(a):
    # seed, layout, time, station, lead
    mask = np.isfinite(a)

    def collapse(x):
        return np.stack([x[..., 0], x[..., 1:].mean(-1), x[..., 6]], -1)

    rmse = np.sqrt(np.nanmean(a.astype(float) ** 2, axis=2))
    perseed = collapse(np.nanmean(rmse, axis=(1, 2)))
    station = np.nanmean(rmse, axis=(0, 1))
    spatial = collapse(
        (space @ np.nan_to_num(station)) / (space @ np.isfinite(station)).clip(1)
    )

    def blocks(v):
        return v.reshape(6, 18, 10, 223, 7).sum(2).transpose(1, 0, 2, 3).reshape(18, -1)

    sq = blocks(np.nan_to_num(a.astype(float)) ** 2)
    count = blocks(mask)
    result = []
    for w in np.array_split(draws, 25):
        z = w @ count
        result.append(
            collapse(
                np.nanmean(
                    np.sqrt((w @ sq) / np.where(z, z, np.nan)).reshape(-1, 6, 223, 7),
                    axis=(1, 2),
                )
            )
        )
    return perseed, np.concatenate(result), spatial
