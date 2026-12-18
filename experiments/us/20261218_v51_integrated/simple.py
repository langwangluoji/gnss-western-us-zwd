"""Closed-form two-parameter comparator with no spatial or lead dependence."""

from records import *


def run(pool=False):
    stats = np.zeros((2, 2))
    for (_, _, w, _, _), x, y, _ in records(True):
        d, l, p = np.moveaxis(y.astype(float), -1, 0)
        keep = np.isfinite(p[..., 0]).any(1) & np.isfinite(p[..., 3]).any(1)
        ok = np.isfinite(p) & keep[:, None, None]
        diff = (d - l)[ok]
        stats[int(w > 0)] += [-np.sum(diff * (l + p)[ok]), np.sum(diff**2)]
    weights = (stats[:, 0] / stats[:, 1]).clip(0, 1)
    if pool:
        weights[:] = np.clip(stats[:, 0].sum() / stats[:, 1].sum(), 0, 1)
    print(weights, flush=True)
    name = "pooled" if pool else "simple"
    rows = []
    for (a, b, w, seed, k), _, y, _ in records(False):
        d, l, p = np.moveaxis(y, -1, 0)
        weight = weights[int(w > 0)]
        e = p + weight * d + (1 - weight) * l
        np.save(out / f"{a}_{b}_{w}_{seed}_{k}_{name}.npy", e.astype("f"))
        with np.errstate(invalid="ignore"):
            n = np.isfinite(e).sum(0)
            rmse = np.nanmean(np.sqrt(np.nansum(e**2, 0) / np.where(n, n, np.nan)), 0)
        rows.append([f"{a}_{b}", w, seed, k, weight, rmse[0], rmse[1:].mean(), rmse[6]])
    pd.DataFrame(
        rows, columns="case hours seed layout weight now future h6".split()
    ).to_csv(here / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
