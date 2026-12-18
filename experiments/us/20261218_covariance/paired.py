"""Time-block and spatial-block sensitivity, shared weights across layouts and seeds."""

from factors import *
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


def main():
    scores = []
    pairs = []
    manifest = []
    for start, end in [(4, 8), (2, 4), (1, 2), (6, 8)]:
        for warm in [True, False]:
            label = f"{start}_{end}_" + ("warm" if warm else "cold")
            prefix = "" if label == "4_8_cold" else label + "_"
            tag = "warm" if warm else "cold"
            paths = [
                out / f"arrive_{prefix}{seed}_{k}.npz"
                for seed in [17, 42]
                for k in sorted(layouts)
                if k.endswith(f"_0.{start}")
            ]
            assert len(paths) == 6 and all(p.exists() for p in paths)
            for p in paths:
                manifest.append([p.name, sha(p)])
            cases = [np.load(p) for p in paths]
            cache = {}
            mask = None
            for method in [
                "old",
                "original",
                "localized",
                "taper",
                "direct",
                "history",
            ]:
                a = np.stack([c[method] for c in cases]).reshape(2, 3, 180, 223, 7, 2)
                e = a[..., 0]
                s = a[..., 1]
                if mask is None:
                    mask = np.isfinite(e)
                assert np.array_equal(mask, np.isfinite(e))
                cache[method] = summarise(e)
                for h, ix in [("h0", [0]), ("future", list(range(1, 7))), ("h6", [6])]:
                    error = e[..., ix]
                    sd = s[..., ix]
                    u = error / sd
                    crps = error * erf(u / np.sqrt(2)) + sd * (
                        np.sqrt(2 / np.pi) * np.exp(-0.5 * u**2) - 1 / np.sqrt(np.pi)
                    )

                    def avg(x):
                        return np.nanmean(
                            np.nanmean(np.where(np.isfinite(u), x, np.nan), axis=(2, 3))
                        )

                    k = ["h0", "future", "h6"].index(h)
                    scores.append(
                        [
                            start * 10,
                            end * 10,
                            tag,
                            method,
                            h,
                            cache[method][0][:, k].mean(),
                            avg(crps),
                            avg(abs(u) <= 1.644854),
                            avg(3.289708 * sd),
                        ]
                    )
            for ref in ("old", "original", "direct", "taper", "history"):
                point, boot, region = [
                    x - y for x, y in zip(cache["localized"], cache[ref])
                ]
                for j, name in enumerate(["h0", "future", "h6"]):
                    pairs.append(
                        [
                            start * 10,
                            end * 10,
                            tag,
                            ref,
                            name,
                            *point[:, j],
                            point[:, j].mean(),
                            *np.quantile(boot[:, j], [0.025, 0.975]),
                            *np.quantile(region[:, j], [0.025, 0.975]),
                        ]
                    )
            print(label, flush=True)
    for name, rows, cols in [
        ("updates", scores, "start end condition method lead rmse crps cov90 width"),
        (
            "update_pairs",
            pairs,
            "start end condition ref lead seed17 seed42 diff time_lo time_hi space_lo space_hi",
        ),
        ("manifest", manifest, "file sha"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            here / (name + ".csv"), index=False, float_format="%.7f"
        )


if __name__ == "__main__":
    main()
