"""Time correlation, spatial variograms, paired error budget. Diagnostics only."""

from inputs import here, cache, layouts, geom, site, hours, orig, joint
from replay import ages
import numpy as np, pandas as pd
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
z = np.load(joint.root / "data_v1/dev.npy", mmap_mode="r")[:, :, 0].astype(float)
times = orig - hours[0]
coords = geom["dev"][:, :2].astype(float) * 1000
group = np.array([site[k] for k in geom["dev_ids"]])
dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
i, j = np.where(np.triu((group[:, None] != group[None]) & (dist > 0), 1))
bins = [0, 10, 25, 50, 100, 150, 250, 400, 800, 2000]


def save(name, rows, cols):
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(here / (name + ".csv"), index=False, float_format="%.7f")
    return df


def moments(x, y):
    u = np.isfinite(x).astype(float)
    v = np.isfinite(y).astype(float)
    a = np.nan_to_num(x)
    b = np.nan_to_num(y)
    n = u.T @ v
    count = n.clip(1)
    sx = a.T @ v
    sy = u.T @ b
    xx = (a * a).T @ v
    yy = u.T @ (b * b)
    xy = a.T @ b
    cov = xy - sx * sy / count
    corr = cov / np.sqrt(((xx - sx * sx / count) * (yy - sy * sy / count)).clip(1e-12))
    return n, corr, (xx + yy - 2 * xy) / (2 * count), cov / count


def spatial(x, tag, rows):
    n, c, g, cov = moments(x, x)
    for lo, hi in zip(bins, bins[1:]):
        m = (dist[i, j] >= lo) & (dist[i, j] < hi) & (n[i, j] >= 90)
        if not m.any():
            continue
        ix = i[m], j[m]
        rows.append(
            [
                *tag,
                lo,
                hi,
                m.sum(),
                len(np.unique(np.r_[ix[0], ix[1]])),
                c[ix].mean(),
                g[ix].mean(),
                cov[ix].mean(),
            ]
        )


def temporal(x, y, tag, rows):
    mask = np.isfinite(x) & np.isfinite(y)
    n = mask.sum(0)
    good = n >= 90

    def center(a):
        a = np.where(mask, a, 0)
        return (a - a.sum(0) / n.clip(1)) * mask

    a = center(x)
    b = center(y)
    corr = (a * b).sum(0) / np.sqrt(((a * a).sum(0) * (b * b).sum(0)).clip(1e-12))
    diff = np.sqrt(np.where(mask, (x - y) ** 2, 0).sum(0) / n.clip(1))
    rows.append(
        [*tag, good.sum(), corr[good].mean(), np.median(corr[good]), diff[good].mean()]
    )


def main():
    s = []
    t = []
    b = []
    direction = []
    a = z[times]
    for k in ages[1:]:
        ok = orig - k >= 429528
        temporal(a[ok], z[times[ok] - k], ["obs", 0, "all", k], t)
    spatial(a, ["obs", 0, "all"], s)
    spatial(z[times + 6] - a, ["change6", 0, "all"], s)
    # Six-hour changes: lagged spatial correlation, west to east vs east to west.
    year = z[hours >= 429528]
    d = year[6:] - year[:-6]
    for axis in [0, 1]:
        other = 1 - axis
        for lo, hi in [(10, 50), (50, 100), (100, 200), (200, 400)]:
            delta = coords[j] - coords[i]
            use = (
                (dist[i, j] >= lo)
                & (dist[i, j] < hi)
                & (abs(delta[:, axis]) > abs(delta[:, other]))
            )
            left = np.where(delta[:, axis] > 0, i, j)[use]
            right = np.where(delta[:, axis] > 0, j, i)[use]
            for lag in (0, 1, 3, 6):
                n, c, *_ = lags[lag]
                valid = (n[left, right] >= 4000) & (n[right, left] >= 4000)
                f = c[left, right][valid]
                r = c[right, left][valid]
                direction.append(
                    [axis, lo, hi, lag, len(f), f.mean(), r.mean(), (f - r).mean()]
                )
    for seed in (17, 42):
        for key in sorted(layouts):
            src = np.load(cache / f"{seed}_{key}_0.npz")
            np.testing.assert_array_equal(src["ends"], orig)
            pred = src["data"].astype(float)
            errors = src["errors"].astype(float)
            e = errors[..., 0]
            np.testing.assert_allclose(e, pred[:, :, 0, 0] - a, atol=0.0001)
            for ind, k in enumerate(ages[1:], 1):
                ok = orig - k >= 429528
                past = pred[:, :, ind, 0] - z[times - k]
                temporal(e[ok], past[ok], ["e0", seed, key, k], t)
            for name, x in [
                ("e0", e),
                ("e6", errors[..., 6]),
                ("delta6", errors[..., 6] - e),
            ]:
                spatial(x, [name, seed, key], s)
            for h in range(1, 7):
                mask = np.isfinite(e) & np.isfinite(errors[..., h])
                x = e[mask]
                y = errors[..., h][mask]
                u = y - x
                v = [np.mean(k) for k in [x * x, u * u, 2 * x * u, y * y]]
                np.testing.assert_allclose(sum(v[:3]), v[3])
                bias = np.nanmean(np.where(mask, errors[..., h], np.nan), axis=0)
                b.append(
                    [
                        seed,
                        key,
                        h,
                        len(x),
                        *v,
                        np.sum(np.nan_to_num(bias) ** 2 * mask.sum(0)) / np.sum(y * y),
                    ]
                )
    save(
        "budget",
        b,
        "seed layout lead n initial increment cross total station_bias_fraction",
    )
    save("direction", direction, "axis lo hi lag pairs positive negative difference")
    save("spatial", s, "field seed layout lo hi pairs sites corr gamma cov")
    save("temporal", t, "field seed layout lag sites corr median diff_rms")


if __name__ == "__main__":
    y = z[hours >= 429528]
    d = y[6:] - y[:-6]
    lags = {k: moments(d[: len(d) - k], d[k:]) for k in [0, 1, 3, 6]}
    main()
