"""Exact contribution to the change in station-macro H6 RMSE (mm)."""

from compare import root, np, here, csv


def parts(e, mask):
    a = e[..., 0]
    d = e[..., 6] - a
    v = np.stack([a * a, d * d, 2 * a * d, e[..., 6] ** 2], -1)
    return np.where(mask[..., None], v, 0).sum(1) / np.maximum(
        mask.sum(1)[..., None], 1
    )


def compare(x, y):
    x, y = x.astype(float), y.astype(float)
    mask = np.isfinite(x[..., 0] + x[..., 6])
    assert np.array_equal(mask, np.isfinite(y[..., 0] + y[..., 6]))
    u, v = parts(x, mask), parts(y, mask)
    den = np.sqrt(u[..., 3]) + np.sqrt(v[..., 3])
    w = (u - v) / np.where(den > 0, den, 1)[..., None]
    s = np.nanmean(np.where(mask.any(1)[..., None], w, np.nan), 1).mean(0)
    np.testing.assert_allclose(s[:3].sum(), s[3], atol=1e-9)
    return s


def main():
    rows = {}
    for seed in [17, 42]:
        baseline = np.load(
            root / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz"
        )["errors"]
        for folder in ["p7_routing", "p8_scale"]:
            for f in sorted((root / folder).glob(f"*_{seed}/done")):
                e = np.load(f.parent / "errors.npz")["errors"]
                for j, density in enumerate((10, 20, 40)):
                    rows.setdefault((f.parent.name[:-3], density), []).append(
                        compare(e[j::3], baseline[j::3])
                    )
    with (here / "components.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "percent", "current", "change", "interaction", "total_h6"])
        for key, s in rows.items():
            if len(s) == 2:
                w.writerow([*key, *np.round(np.mean(s, 0), 6)])


if __name__ == "__main__":
    main()
