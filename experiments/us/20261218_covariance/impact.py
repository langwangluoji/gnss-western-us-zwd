from factors import *

missing = "missing" in sys.argv
from score import macro
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
a = np.load(out / ("missing.npy" if missing else "freeze.npy")).reshape(
    2, 3, 3, 180, 223, 7
)
assert np.array_equal(
    np.isfinite(a), np.broadcast_to(np.isfinite(a[:, :, :1]), a.shape)
)
rg = np.random.default_rng(71)


def estimate(data):
    return np.nanmean(np.sqrt(np.nanmean(data.astype(float) ** 2, axis=3)), axis=(1, 3))


h = estimate(a)
n = np.isfinite(a).reshape(2, 3, 3, 18, 10, 223, 7).sum(4)
ss = np.nansum(a.astype(float).reshape(2, 3, 3, 18, 10, 223, 7) ** 2, 4)
sim = []
for weights in np.array_split(rg.multinomial(18, [1 / 18] * 18, 1000), 50):

    def project(x):
        return (weights @ np.moveaxis(x, 3, 0).reshape(18, -1)).reshape(
            len(weights), 2, 3, 3, 223, 7
        )

    m = project(n)
    sim.append(
        np.nanmean(np.sqrt(project(ss) / np.where(m, m, np.nan)), axis=(1, 2, 4))
    )
samples = np.concatenate(sim)
rows = []
for k, i, tag in [(1, 0, "west-control"), (2, 0, "east-control"), (1, 2, "west-east")]:
    for lead, sl in [("h0", [0]), ("mean1_6", range(1, 7)), ("h6", [6])]:
        effect = (h[:, k] - h[:, i])[:, sl].mean(-1)
        draws = (samples[:, k] - samples[:, i])[:, sl].mean(-1)
        rows.append(
            [tag, lead, *effect, effect.mean(), *np.quantile(draws, [0.025, 0.975])]
        )
df = pd.DataFrame(rows, columns="comparison metric seed17 seed42 diff lo hi".split())
df.to_csv(here / ("missing.csv" if missing else "impact.csv"), index=False)
print(df.to_string(index=False))
print(h.mean(0))
print(np.isfinite(a[0, 0, 0]).any(0).sum(0))
