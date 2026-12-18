"""Compare available directional predictors of six-hour change to residual association."""

from inputs import cache, layouts, geom, here, hours, orig, joint
from structure import save, z, coords, times
import numpy as np


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    n = ok.sum(0)

    def center(a):
        a = np.where(ok, a, 0.0)
        return (a - a.sum(0) / n.clip(1)) * ok

    a = center(x)
    b = center(y)
    return (a * b).sum(0) / np.sqrt(((a * a).sum(0) * (b * b).sum(0)).clip(1e-12)), n


def main():
    ref = np.load(joint.root / "data_v1/train.npy", mmap_mode="r")[:, :, 0]
    now = times[1:]
    assert (hours[now - 6] >= 429528).all()
    rows = []
    for key in sorted(layouts):
        ids = layouts[key]
        dx, dy = (geom["train"][ids, :2] * 1000 - coords[:, None]).transpose(2, 0, 1)
        r = np.hypot(dx, dy)
        change = (ref[now][:, ids] - ref[now - 6][:, ids]).astype(float)
        target = z[now + 6] - z[now]
        eastwest = (r >= 100) & (r < 200) & (abs(dx) > abs(dy))

        def mean(mask):
            n = np.isfinite(change).astype(float) @ mask.T
            return np.where(n > 0, np.nan_to_num(change) @ mask.T / n.clip(1), np.nan)

        west = mean(eastwest & (dx < 0))
        east = mean(eastwest & (dx > 0))
        for seed in (17, 42):
            err = np.load(cache / f"{seed}_{key}_0.npz")["errors"][1:].astype(float)
            # Truth minus prediction is the required correction.
            mask = np.isfinite(west + east + target + err[..., 6] + err[..., 0])
            for label, y in [
                ("observed_change", target),
                ("needed_correction", -err[..., 6]),
                ("predicted_change", target + err[..., 6] - err[..., 0]),
            ]:
                a, n = corr(west, np.where(mask, y, np.nan))
                b, _ = corr(east, np.where(mask, y, np.nan))
                valid = n >= 90
                assert valid.sum() > 0
                rows.append(
                    [
                        key,
                        seed,
                        label,
                        valid.sum(),
                        a[valid].mean(),
                        b[valid].mean(),
                        (a - b)[valid].mean(),
                    ]
                )
    df = save("upstream", rows, "layout seed signal stations west east diff")
    print(df.groupby("signal").mean(numeric_only=True))


if __name__ == "__main__":
    main()
