"""Paired spatial strata and replay diagnostics, with no station-level release."""

import sys
from pathlib import Path
import pandas as pd, numpy as np
from metrics import root, here, old, out, bootstrap
from memory import sp, extra
from run import geom
from score import macro

layouts = {**sp["layouts"], **extra}
names = sorted(layouts)
cache = out / "archive"


def read(arm, seed):
    if arm.startswith("lag_"):
        return np.load(cache / f"{arm[4:]}_{seed}.npy")
    path = (old if arm in ("joint", "temporal") else out) / f"{arm}_{seed}"
    items = {}
    for p in [path, path / "dense"]:
        a = np.load(p / "errors.npz")
        items.update(zip(a["layouts"], a["errors"]))
    return np.stack([items[k] for k in names])


def strata():
    info = pd.read_csv(root / "data_v1/split.csv").set_index("station")
    q = info.loc[geom["dev_ids"]]
    assert np.allclose(q.height, geom["dev"][:, 2] * 3000, atol=0.1)

    def xy(df):
        return df[["x", "y"]].values

    masks = {}
    for key in names:
        refs = info.loc[geom["train_ids"][layouts[key]]]
        dist = np.linalg.norm(xy(q)[:, None] - xy(refs)[None], axis=-1) / 1000
        near = dist.min(1)
        dh = abs(q.height.values - refs.height.values[dist.argmin(1)])
        relief = refs.height.values[dist.argsort(1)[:, :16]].std(1)
        masks[key] = {
            "near": near < 50,
            "remote": near >= 50,
            "low": q.height.values < 1000,
            "high": q.height.values >= 1000,
            "small_dh": dh < 300,
            "large_dh": dh >= 300,
            "coast": q.coast_km.values < 50,
            "inland": q.coast_km.values >= 50,
            "flat_network": relief < 300,
            "rugged_network": relief >= 300,
        }
    return masks


def main():
    masks = strata()
    rows = []
    blocks = {}
    replay = [
        "lag_base",
        "lag_means",
        "lag_scales",
        "lag_contrasts",
        "lag_current",
        "lag_last",
        "lag_memory",
        "lag_spatial",
    ]
    for seed in [17, 42]:
        ref = read("joint", seed)
        for arm in ["joint", "temporal", "one", "series", "field", "coupled", *replay]:
            a = read(arm, seed)
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(ref))
            if arm == "lag_base":
                np.testing.assert_allclose(a, ref, atol=0.001)
            if arm in replay:
                blocks[seed, arm] = np.mean([bootstrap(a[i::5]) for i in range(5)], 0)
            for key, e in zip(names, a):
                n = np.isfinite(e).sum(0)
                rmse = np.sqrt(
                    np.nansum(e.astype(float) ** 2, axis=0) / np.where(n, n, np.nan)
                )
                for label, m in masks[key].items():
                    ok = m & np.isfinite(rmse).all(1)
                    if not ok.any():
                        continue
                    h = rmse[ok].mean(0)
                    rows.append(
                        [seed, arm, key, label, ok.sum(), h[0], h[1:].mean(), h[6]]
                    )
    frame = pd.DataFrame(
        rows, columns="seed arm layout stratum sites h0 mean1_6 h6".split()
    )
    frame.to_csv(here / "strata.csv", index=False, float_format="%.7f")
    rows = []
    for i, arm in enumerate(replay):
        for other in replay[:i]:
            delta = np.mean([blocks[s, arm] - blocks[s, other] for s in (17, 42)], 0)
            for k, m in enumerate(["h0", "mean1_6", "h6"]):
                rows.append(
                    [
                        arm,
                        other,
                        m,
                        delta[0, k],
                        *np.quantile(delta[1:, k], [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(rows, columns="arm ref metric diff lo hi".split()).to_csv(
        here / "replay_pairs.csv", index=False, float_format="%.7f"
    )


if __name__ == "__main__":
    main()
