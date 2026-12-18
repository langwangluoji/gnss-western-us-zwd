"""Separate observed-station diagnostic. No past dev errors enter any blind model."""

import numpy as np, pandas as pd
from inputs import joint, geom, here, cache, layouts, cal, orig, hours, site
from structure import save, z, coords, group, times
from score import macro
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")
root = joint.root / "data_v1"


from inputs import sha
from probe import bootstrap


def station():
    train = np.load(root / "train.npy", mmap_mode="r")[:, cal, 0]
    rows = []
    blocks = {}
    manifest = pd.read_csv(
        here.parent / "20261216_v45_temporal/manifest.csv"
    ).set_index(["model", "seed"])
    for seed in [17, 42]:
        buffer = {}
        old = {}
        for sub, field in [("", "low_errors"), ("dense", "dense_errors")]:
            path = joint.root / f"v45_temporal/adaptive_{seed}" / sub / "errors.npz"
            assert sha(path) == manifest.loc[("adaptive", seed), field]
            archive = np.load(path)
            np.testing.assert_array_equal(archive["origins"], orig)
            old.update(zip(archive["layouts"], archive["errors"]))
        for key in sorted(layouts):
            for fit in [1, 0]:
                src = np.load(cache / f"{seed}_{key}_{fit}.npz")
                idx = src["ends"] - hours[0]
                truth = train if fit else z
                e = src["errors"].astype(float)
                past = src["data"][:, :, 1, 0] - truth[idx - 1]
                if fit:
                    assert src["ends"].max() + 6 < 429528
                    beta = np.nansum(past[..., None] * e, (0, 1)) / np.nansum(
                        np.where(np.isfinite(e), past[..., None] ** 2, 0), (0, 1)
                    )
                    continue
                # One lagged observed residual ONLY in this counterfactual control.
                assert np.array_equal(src["ends"], orig)
                common = np.isfinite(past) & (src["ends"][:, None] > 429528)
                y = np.where(common[..., None], e, np.nan)
                corr = y - beta * past[..., None]
                persist = truth[idx - 1, :, None] - truth[
                    idx[:, None] + np.arange(7)
                ].transpose(0, 2, 1)
                for arm, data in [
                    ("matched", y),
                    ("lag_error", corr),
                    ("v45", old[key]),
                    ("persist", persist),
                    ("unit", y - past[..., None]),
                ]:
                    data = np.where(common[..., None], data, np.nan)
                    np.testing.assert_array_equal(np.isfinite(data), np.isfinite(y))
                    buffer.setdefault(arm, []).append(data)
                    h = macro(data[None])
                    rows.append(
                        [
                            seed,
                            key,
                            arm,
                            np.isfinite(data[..., 0]).sum(),
                            beta[0],
                            beta[-1],
                            *h,
                            h[1:].mean(),
                        ]
                    )
        for arm, arr in buffer.items():
            blocks[arm, seed] = np.mean(
                [bootstrap(np.stack(arr[i::5])) for i in range(5)], 0
            )
    pairs = []
    for base in ("matched", "persist", "v45", "unit"):
        avg = np.mean(
            [blocks["lag_error", seed] - blocks[base, seed] for seed in (17, 42)], 0
        )
        for k, m in enumerate(("h0", "mean1_6", "h6")):
            pairs.append([base, m, avg[0, k], *np.quantile(avg[1:, k], [0.025, 0.975])])
    save("observed_pairs", pairs, "ref metric diff lo hi")
    d = save(
        "observed_only",
        rows,
        "seed layout arm n beta0 beta6 h0 h1 h2 h3 h4 h5 h6 mean1_6",
    )
    print(d.groupby("arm").mean(numeric_only=True).to_string())


def close():
    rows = []
    for role in ("dev", "train"):
        a = np.load(root / (role + ".npy"), mmap_mode="r")[
            hours >= 429528, :, 0
        ].astype(float)
        xy = geom[role][:, :2].astype(float) * 1000
        groups = np.array([site[k] for k in geom[role + "_ids"]])
        d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
        i, j = np.where(np.triu(groups[:, None] == groups[None], 1))
        for x, y in zip(i, j):
            delta = a[:, x] - a[:, y]
            n = np.isfinite(delta).sum()
            rows.append(
                [
                    role,
                    d[x, y] * 1000,
                    n,
                    np.sqrt(np.nanmean(delta**2)) if n >= 720 else np.nan,
                    np.nanstd(delta) if n >= 720 else np.nan,
                ]
            )
    d = save("collocation", rows, "pool distance_m hours rmse sd")
    print(
        d.groupby("pool").agg(
            {"hours": ["min", "max", "size"], "rmse": ["count", "median", "min", "max"]}
        )
    )


def density():
    data = []
    for seed in [17, 42]:
        for key in sorted(layouts):
            a = np.load(cache / f"{seed}_{key}_0.npz")
            e = a["errors"].astype(float)
            rmse = np.sqrt(np.nanmean(e**2, axis=0))
            ref = geom["train"][layouts[key]]
            dist = np.linalg.norm(coords[:, None] - ref[None, :, :2] * 1000, axis=2)
            dh = abs(geom["dev"][:, 2] - ref[dist.argmin(1), 2]) * 3000
            for groupname, mask in [
                ("all", np.ones(len(dist), bool)),
                ("near", dist.min(1) < 50),
                ("far", dist.min(1) >= 50),
                ("low_dh", dh < 300),
                ("high_dh", dh >= 300),
            ]:
                valid = mask & np.isfinite(rmse).all(-1)
                h = rmse[valid].mean(0)
                data.append(
                    [
                        seed,
                        key,
                        int(100 * float(key.split("_")[1])),
                        groupname,
                        valid.sum(),
                        np.median(dist.min(1)[valid]),
                        h[0],
                        h[1:].mean(),
                        h[6],
                    ]
                )
    d = save("density", data, "seed layout pct group sites median_km h0 mean1_6 h6")
    print(d[d.group == "all"].groupby("pct").mean(numeric_only=True))


if __name__ == "__main__":
    station()
    close()
    density()
