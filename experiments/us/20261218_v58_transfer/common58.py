"""Compare current-time ensemble predictions on historical common keys only."""

from report58 import cache, np, pd, here
from pathlib import Path

pack = Path("artifacts/campaigns/europe_transfer_20261126/cache")
archive = np.load(pack / "comparison_arrays.npz")
raw = np.load(pack / "data.npz")
keep = raw["role"] == "confirm"
np.testing.assert_array_equal(raw["hours"][-1464:], archive["hours"])
y = archive["target"][:, keep]
np.testing.assert_allclose(
    y, raw["values"][-1464:, keep, 0], atol=0.001, equal_nan=True
)
mask = archive["valid"][:, keep].astype(bool)
assert np.isfinite(y[mask]).all()
pred = {"legacy": archive["original"][:, keep], "p14": archive["ours"][:, keep]}
for arm in ("blind", "joint"):
    pred[arm] = np.mean(
        [np.load(cache / f"eu_{arm}_{s}.npy")[..., 0] for s in [17, 42]], 0
    )
rows = []
for name, v in pred.items():
    assert np.isfinite(v[mask]).all()
    diff = v.astype(float) - y
    rmse = np.sqrt(np.mean(diff[mask] ** 2))
    by_station = [
        np.sqrt(np.mean(diff[m, j] ** 2)) for j, m in enumerate(mask.T) if m.any()
    ]
    rows.append([name, mask.sum(), len(by_station), rmse, np.mean(by_station)])
df = pd.DataFrame(rows, columns="model n stations pooled station_macro".split())
assert abs(df.pooled[0] - 17.1472) < 0.001 and abs(df.pooled[1] - 15.9279) < 0.001
print(df)
df.to_csv(here / "common_eu.csv", index=False)
