"""Precompute causal station summaries and fixed terrain profiles. No 2020 labels."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

ROOT = Path("artifacts/ground_field_v2")
DATA = ROOT / "data_v1"
CACHE = ROOT / "v32"
CFG = json.loads((ROOT / "tongji_v3/formal_01/contract.json").read_text())
BINS = (0, 1, 3, 6, 12, 24, 48, 96, 168, 336, 504, 720)


def summarize(x, t):
    # x covers only conditioning channels. Prefix sums use double precision.
    assert t.min() >= 719 and t.max() < len(x)

    def sums(v):
        cs = np.concatenate([np.zeros_like(v[:1]), np.cumsum(v, axis=0, dtype=float)])
        return np.stack(
            [cs[t + 1 - a] - cs[t + 1 - b] for a, b in zip(BINS, BINS[1:])], 2
        )

    mask = np.isfinite(x)
    n = sums(mask)
    avg = sums(np.where(mask, x, 0)) / n.clip(1)
    avg = np.where(
        n, (avg - CFG["normalization"]["mean"]) / CFG["normalization"]["std"], 0
    )
    return np.stack([avg, n / np.diff(BINS)[None, None, :, None]], -1).astype("f")


def profiles(src, xy):
    # Sample along each edge, relative to the line between endpoint elevations.
    lon, lat = xy.T
    t = np.linspace(0, 1, 33)
    x, y = (~src.transform) * (
        lon[:, None, None] * (1 - t) + lon[None, :, None] * t,
        lat[:, None, None] * (1 - t) + lat[None, :, None] * t,
    )
    z = dem[
        y.astype(int).clip(0, src.height - 1), x.astype(int).clip(0, src.width - 1)
    ].astype("f")
    valid = (z != src.nodata) & (x >= 0) & (y >= 0) & (x < src.width) & (y < src.height)
    z = np.where(valid, z, 0)
    n = valid.sum(-1).clip(1)
    line = z[..., :1] * (1 - t) + z[..., -1:] * t
    barrier = np.where(valid, z - line, 0).max(-1)
    relief = np.sqrt(np.maximum(0, (z * z).sum(-1) / n - (z.sum(-1) / n) ** 2))
    ok = valid[..., 0] & valid[..., -1] & (n >= 25)
    return np.stack(
        [np.where(ok, barrier / 1000, 0), np.where(ok, relief / 500, 0), ok], -1
    ).astype("f")


def build():
    global dem
    CACHE.mkdir(exist_ok=True)
    split = CFG["split"]
    loc = pd.read_csv(
        DATA / "split.csv", dtype={"station": str}, keep_default_na=False
    ).set_index("station")
    geo = np.load(DATA / "geometry.npz")
    plan = np.load(ROOT / "v31_calibration/formal_design.npz")
    hours = np.load(DATA / "hours.npy")
    cut = int(np.datetime64("2019-01-01", "h").astype(int))
    assert np.all(np.diff(hours) == 1)
    raw = np.load(DATA / "train.npy", mmap_mode="r")
    dev = np.load(DATA / "dev.npy", mmap_mode="r")
    with rasterio.open(ROOT / "dem_v1/west_srtm_3s.tif") as src:
        dem = src.read(1)
        layouts = [v for k, v in split["layouts"].items() if k.endswith("_0.2")]
        for i in range(9):
            fit = i < 6
            role = "train" if fit else "dev"
            c = plan[f"c_{i}_182"] if fit else np.array(layouts[i - 6])
            q = plan[f"q_{i}"] if fit else np.arange(len(geo["dev"]))
            issue = plan["origins"] if fit else np.array(CFG["origins"])
            assert set(c) <= set(split["fit"])
            assert len(c) == 182 and (not fit or set(q) <= set(split["fit"]))
            assert (
                issue.max() + 6 < cut
                if fit
                else issue.min() >= cut and issue.max() + 6 < cut + 8760
            )
            a = geo["train_ids"][c]
            b = geo[role + "_ids"][q]
            assert not set(loc.loc[a].physical_group) & set(loc.loc[b].physical_group)
            t = issue - hours[0]
            x = summarize(raw[: t.max() + 1, c], t)
            target = (raw if fit else dev)[t[:, None] + np.arange(7), :, 0][
                :, :, q
            ].transpose(0, 2, 1)
            edge = profiles(src, loc.loc[a, ["lon", "lat"]].to_numpy())
            np.savez(
                CACHE / f"block{i}.npz",
                x=x,
                y=target,
                geo=geo["train"][c],
                query=geo[role][q],
                edge=edge,
                issue=issue,
            )
            print(i, x.shape, target.shape, float(edge[..., 2].mean()), flush=True)


if __name__ == "__main__":
    build()
