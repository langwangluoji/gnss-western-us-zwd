"""Descriptive residual covariance, never used during fitting."""

from compare import here, root, csv, np


def main():
    with (here / "covariance.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "model percent seed bias0 bias_change sd0 sd_change cov correlation twice_bias_product mse6 major_sd minor_sd angle_deg".split()
        )
        for seed in [17, 42]:
            paths = {
                "joint": root
                / f"tongji_v3/formal_01/checkpoints/joint_off_mean_{seed}/errors.npz"
            }
            for folder in ["p7_routing", "p8_scale"]:
                for done in sorted((root / folder).glob(f"*_{seed}/done")):
                    paths[done.parent.name[:-3]] = done.parent / "errors.npz"
            for name, path in paths.items():
                data = np.load(path)["errors"]
                for i, d in enumerate([10, 20, 40]):
                    a = data[i::3, ..., 0].astype(float)
                    b = data[i::3, ..., 6] - a
                    ok = np.isfinite(a + b)
                    x = np.stack([a[ok], b[ok]])
                    mu = x.mean(1)
                    cov = np.cov(x, ddof=0)
                    sd = np.sqrt(cov.diagonal())
                    corr = cov[0, 1] / sd.prod()
                    eig, vec = np.linalg.eigh(cov)
                    angle = np.degrees(np.arctan2(*vec[::-1, -1])) % 180
                    mse = (x.sum(0) ** 2).mean()
                    np.testing.assert_allclose(cov.sum() + mu.sum() ** 2, mse)
                    w.writerow(
                        [
                            name,
                            d,
                            seed,
                            *np.round(
                                [
                                    *mu,
                                    *sd,
                                    cov[0, 1],
                                    corr,
                                    2 * mu.prod(),
                                    mse,
                                    *np.sqrt(eig[::-1]),
                                    angle,
                                ],
                                6,
                            ),
                        ]
                    )


if __name__ == "__main__":
    main()
