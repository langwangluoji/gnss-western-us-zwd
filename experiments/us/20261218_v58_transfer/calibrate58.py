"""Lead and predicted-scale conditional calibration with a shared t copula."""

from pathlib import Path
import sys

here = Path(__file__).resolve().parent
prior = here.parent / "20261218_v57_frozen"
sys.path.insert(0, str(prior))
from score57 import marginal, orig, target
from law57 import np, pd, cache, old, root, json, pairs, evaluate, sha
from scipy.stats import t

nu, k, _ = json.loads((prior / "laws.json").read_text())["student"]


def fit():
    files = sorted(old.glob("control_*.npz"))
    assert len(files) == 30
    sig = np.concatenate([np.load(p)["s"].reshape(-1, 7) for p in files])
    e = np.concatenate(
        [np.load(old / ("e_" + p.stem + ".npy")).reshape(-1, 7) for p in files]
    )
    bins = []
    for j in range(7):
        s = sig[:, j]
        v = abs(e[:, j] / s)
        cut = np.quantile(s, [0.2, 0.4, 0.6, 0.8])
        idx = np.searchsorted(cut, s)
        scales = [np.nanquantile(v[idx == i], 0.9) / t.ppf(0.95, nu) for i in range(5)]
        bins.append([cut.tolist(), scales])
    (here / "scales.json").write_text(json.dumps(bins, indent=2))
    return bins


def main():
    bins = fit()
    y = np.load(target)[:, :, 0][orig[:, None] + np.arange(7)].transpose(0, 2, 1)
    results = []
    uni = []
    for p in sorted(cache.glob("control_*.npz")):
        with np.load(p) as file:
            z = dict(file)
        s = z["s"].astype(float)
        e = z["p"].astype(float) - y
        factors = np.stack(
            [
                np.array(v)[np.searchsorted(cut, s[..., j])]
                for j, (cut, v) in enumerate(bins)
            ],
            -1,
        )
        for name, f in [("global", k), ("conditional", factors)]:
            z["s"] = s * f
            uni.append([p.stem, name, *marginal(e[..., 1:], z["s"][..., 1:], nu, 1, 1)])
            for typ, a in pairs(z, e, "test"):
                results.append([p.stem, name, typ, *evaluate(a, nu, 1, 1)])
    for tag, rows, cols in [
        ("conditional_joint", results, "file model kind nll coverage area"),
        ("conditional_margin", uni, "file model nll crps coverage width"),
    ]:
        df = pd.DataFrame(rows, columns=cols.split())
        df.to_csv(here / (tag + ".csv"), index=False)
        print(
            df.groupby(["model", "kind"] if "kind" in df else "model").mean(
                numeric_only=True
            )
        )


if __name__ == "__main__":
    main()
