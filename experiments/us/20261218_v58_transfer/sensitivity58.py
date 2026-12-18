"""European spatial block attribution for the two retrained architectures."""

from report58 import cache, np, pd, here

src = np.load("artifacts/campaigns/europe_transfer_20261126/cache/data.npz")
q = src["role"] == "confirm"
xy = src["xy"][q]
val = src["values"][-1464:, q, 0]
y = np.stack(
    [
        np.pad(val, ((0, 6), (0, 0)), constant_values=np.nan)[i : i + 1464]
        for i in range(7)
    ],
    -1,
)
good = np.isfinite(y).any(0).all(-1)
assert good.sum() == 59


def rmse(arm):
    return np.mean(
        [
            np.sqrt(
                np.nanmean(
                    (
                        np.load(cache / f"eu_{arm}_{s}.npy")[:, good].astype(float)
                        - y[:, good]
                    )
                    ** 2,
                    axis=0,
                )
            )
            for s in (17, 42)
        ],
        0,
    )


delta = rmse("joint") - rmse("blind")
group = np.unique(np.floor(xy[good] / 200), axis=0, return_inverse=True)[1].ravel()
n = group.max() + 1
w = np.random.default_rng(58).multinomial(n, [1 / n] * n, 2000)[:, group]
rows = []
for label, v in [
    ("current", delta[:, 0]),
    ("plus6", delta[:, 1]),
    ("future", delta[:, 1:].mean(1)),
    ("plus36", delta[:, -1]),
]:
    rows.append(
        [
            label,
            n,
            (v < 0).sum(),
            v.mean(),
            *np.percentile((w @ v) / w.sum(1), [2.5, 97.5]),
        ]
    )
df = pd.DataFrame(rows, columns="lead blocks improved_stations delta low high".split())
print(df)
df.to_csv(here / "europe_spatial.csv", index=False)
