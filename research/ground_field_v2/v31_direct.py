"""Replay old matched temperature/pressure arms on the same weather subsets."""

from research.ground_field_v2.v31_meteo import *


def check():
    rows = []
    rng = np.random.default_rng(311)
    days = (td - td[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    md = meteo(primary, dg, td)
    _, z, _ = inputs(primary, True, 17)
    masks = {
        "all": np.ones(md.shape[:-1], bool),
        "cool24": md[..., 2] <= -6,
        "pressure6": abs(md[..., 5]) >= 4,
        "wetRise6": z[..., 0, 2] >= 10,
    }
    for label, mask in masks.items():
        for h in (0, 6):
            diffs = []
            point = []
            for seed in seeds:
                results = []
                for arm in ["joint", "tp"]:
                    ar = np.load(
                        folder(seed).parent / f"{arm}_off_mean_{seed}/errors.npz"
                    )
                    assert np.array_equal(ar["origins"], td)
                    e = ar["errors"][
                        [list(ar["layouts"]).index(k) for k in primary], :, :, h
                    ].astype(float)
                    v = np.where(mask, e, np.nan)
                    count = np.isfinite(v).sum((0, 2))
                    ss = np.nansum(v * v, (0, 2))
                    den = tw @ count
                    results.append(
                        (
                            np.sqrt(ss.sum() / count.sum()),
                            np.sqrt((tw @ ss) / np.where(den, den, np.nan)),
                        )
                    )
                point.append([r[0] for r in results])
                diffs.append(results[1][1] - results[0][1])
            a, b = np.mean(point, 0)
            lo, hi = np.nanquantile(np.mean(diffs, 0), [0.025, 0.975])
            rows.append(
                dict(
                    event=label,
                    h=h,
                    n=count.sum(),
                    origins=(count > 0).sum(),
                    joint=a,
                    tp=b,
                    delta=b - a,
                    lo=lo,
                    hi=hi,
                )
            )
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(dest / "direct.csv", index=False)


if __name__ == "__main__":
    check()
