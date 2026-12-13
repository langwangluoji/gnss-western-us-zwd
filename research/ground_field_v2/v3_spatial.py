"""2019 matched spatial audit. Run from repository root with PYTHONPATH=src;."""

from collections import OrderedDict
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from gnss_field.ground_field.refinement import climatology_features
from research.ground_field_v2.publication_run import (
    Development,
    OUT,
    EVIDENCE,
    V4,
    V5,
    kriging_prediction,
)
from research.ground_field_v2.publication_evaluate import (
    load_trees,
    tree_predictions,
    grid_model,
    gpt_predictions,
    station_frame,
    make_features,
)


def read(p):
    return json.loads(p.read_bytes())


base = OUT.parent
cache = base / "spatial_v3_2019"
cache.mkdir(exist_ok=True)
dst = EVIDENCE.parent / "20261212_station_graph"
ds = Development()
g = ds.geo["dev"]
q = len(g)
layouts = list(ds.layouts)
truth = np.stack([ds.labels(int(t), np.arange(q), "dev") for t in ds.origins])
ref = read(EVIDENCE / "development_selected.json")
kr = read(OUT / "kriging.json")
assert ref["identity"] == kr["identity"]


def macro(e):
    n = np.isfinite(e).sum(0)
    return np.nanmean(
        np.sqrt(np.nansum(e.astype(float) ** 2, 0) / np.where(n, n, np.nan)), 0
    )


def replay():
    trees = load_trees(read(EVIDENCE / "tree_selection.json")["selected_depth"])
    gp = gpt_predictions(grid_model(), ds.origins, station_frame("dev"))
    coef = np.asarray(read(V4 / "protocol.json")["climatology_coefficients"])
    clim = (
        climatology_features(
            np.broadcast_to(g[None, :, None, :], (*truth.shape, 8)),
            np.broadcast_to(ds.origins[:, None, None] + np.arange(7), truth.shape),
        )
        @ coef
    )
    for key, c in ds.layouts.items():
        print(key, flush=True)
        x = np.concatenate(
            [
                make_features(
                    ds.train, int(t - ds.hours[0]), c, ds.geo["train"], g, int(t)
                )
                for t in ds.origins
            ]
        )
        pred = tree_predictions(trees, x, q)
        buf = OrderedDict()
        pred["kriging_h"] = np.stack(
            [
                kriging_prediction(
                    ds, int(t), c, g, kr["selected"], np.asarray(kr["beta"]), buf
                )[0]
                for t in ds.origins
            ]
        )[:, :, None]
        pred.update(gpt3=gp, climate=clim)
        sg = ds.geo["train"][c]
        dist = np.linalg.norm(g[:, None, :2] - sg[None, :, :2], axis=-1) * 1000
        dz = (sg[None, :, 2] - g[:, None, 2]) * 3000
        v = ds.train[ds.origins[:, None] - ds.hours[0], c, 0].astype(float)
        ok = np.isfinite(v)
        assert ok.any(1).all()
        w = 1 / np.maximum(dist**2, 1)
        for name, m in [("idw", 1), ("idw_h", np.exp(dz / 3000))]:
            pred[name] = ((np.nan_to_num(v) @ (w * m).T) / (ok @ w.T))[:, :, None]
        near = np.where(ok[:, None, :], dist, np.inf).argmin(2)
        idx = (np.arange(q), near)
        errors = {k: a - truth for k, a in pred.items()}
        for k, row in ref["layouts"][key].items():
            np.testing.assert_allclose(
                macro(errors[k]),
                [row[str(h)]["rmse_macro_mm"] for h in range(7)],
                atol=0.0001,
            )
        np.savez(cache / (key + ".npz"), dist=dist[idx], dz=np.abs(dz[idx]), **errors)


def compare():
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib import font_manager

    if Path("C:/Windows/Fonts/msyh.ttc").exists():
        font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update(
        {"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False}
    )
    files = [np.load(cache / (k + ".npz")) for k in layouts]

    def stack(k):
        return np.stack([a[k] for a in files])

    errors = {k: [stack(k)] for k in ("climate", "gpt3", "idw", "idw_h", "kriging_h")}
    for v in ("zwd", "tp"):
        errors["xgb_" + v] = [stack(f"xgb_{v}_{s}") for s in (17, 42)]
    for k in ["hybrid", "oldTP", "space", "joint", "tp", "time", "fixed"]:
        errors[k] = []
        for s in (17, 42):
            path = (
                V4 / "mean" / f"hybrid_{s}" / "mean_evaluation.npz"
                if k == "hybrid"
                else (
                    V5 / "mean" / f"tp_{s}" / "mean_evaluation.npz"
                    if k == "oldTP"
                    else base
                    / "tongji_v3/formal_01/checkpoints"
                    / f"{k}_off_mean_{s}"
                    / "errors.npz"
                )
            )
            with np.load(path) as a:
                assert a["layouts"].tolist() == layouts and np.array_equal(
                    a["origins"], ds.origins
                )
                e = a["errors"].astype(float)
                if "mask" in a:
                    e[~a["mask"].astype(bool)] = np.nan
                errors[k].append(e)
    valid = np.broadcast_to(np.isfinite(truth), (9, *truth.shape))
    for name, ee in errors.items():
        for e in ee:
            assert np.array_equal(np.isfinite(e), valid), name
    f = station_frame("dev")
    assert list(f.station) == list(ds.geo["dev_ids"])
    rows = []
    dist, dz = stack("dist"), stack("dz")
    bins = {
        "distance_km": (dist, [25, 50, 100, 200]),
        "height_gap_m": (dz, [300, 500, 1000]),
        "altitude_m": (f.height.to_numpy(), [500, 1500]),
        "coast_km": (f.coast_km.to_numpy(), [50, 200]),
    }
    i, j = np.triu_indices(q, 1)
    km = np.linalg.norm(g[i, :2] - g[j, :2], axis=1) * 1000
    maps = {}
    rng = np.random.default_rng(1312)
    days = (ds.origins - ds.origins[0]) // 24
    blocks = ((rng.integers(365, size=(1000, 53, 1)) + np.arange(7)) % 365).reshape(
        1000, -1
    )[:, :365]
    tw = np.stack([np.bincount(b, minlength=365)[days] for b in blocks]).astype(float)
    _, group = np.unique(np.floor(g[:, :2] * 10), axis=0, return_inverse=True)
    ng = group.max() + 1
    sw = rng.multinomial(ng, np.ones(ng) / ng, 1000)[:, group].astype(float)
    reps = {}
    for density in (10, 20, 40):
        ix = np.array([k.endswith("_" + str(density / 100)) for k in layouts])
        assert ix.sum() == 3
        for name, ee in errors.items():
            z = np.stack([e[ix, :, :, 0] for e in ee])

            def report(kind, label, v):
                n = np.isfinite(v).sum(2)
                if not n.any():
                    return
                rm = np.sqrt(np.nansum(v**2, 2) / np.where(n, n, np.nan))
                keep = n.sum(-1) > 0
                rows.append(
                    [
                        density,
                        name,
                        kind,
                        label,
                        int(n[0].sum()),
                        int((n[0].sum(0) > 0).sum()),
                        np.nanmean(rm[keep], 1).mean(),
                        np.nanmean(abs(v)),
                        np.nanmean(v),
                        np.nanpercentile(abs(v), 95),
                    ]
                )

            report("all", "all", z)
            months = pd.to_datetime(ds.origins, unit="h").month.to_numpy()
            for si, season in enumerate(("DJF", "MAM", "JJA", "SON")):
                report("season", season, z[:, :, (months % 12) // 3 == si])
            for kind, (values, edges) in bins.items():
                a = values[ix] if values.ndim == 3 else values
                for lo, hi in zip([-np.inf] + edges, edges + [np.inf]):
                    mask = (a >= lo) & (a < hi)
                    if np.any(mask & valid[ix, :, :, 0]):
                        report(kind, f"{lo}:{hi}", np.where(mask, z, np.nan))
            for lo, hi in [(0, 10), (10, 25), (25, 50), (50, 100)]:
                m = (km > lo) & (km <= hi)
                report("pair_km", f"{lo}:{hi}", z[:, :, :, i[m]] - z[:, :, :, j[m]])
            if density == 20:
                count = np.isfinite(z).sum(2)
                station = np.sqrt(np.nansum(z**2, 2) / np.where(count, count, np.nan))
                maps[name] = np.mean(station, axis=(0, 1))
                spatial = np.nanmean(
                    (np.nan_to_num(station) @ sw.T)
                    / (np.isfinite(station).astype(float) @ sw.T),
                    axis=1,
                ).mean(0)
                w = z.transpose(2, 0, 1, 3).reshape(180, -1)
                den = tw @ np.isfinite(w).astype(float)
                temp = np.sqrt((tw @ np.nan_to_num(w**2)) / np.where(den, den, np.nan))
                reps[name] = np.stack(
                    [
                        np.nanmean(temp.reshape(1000, len(ee), 3, q), 3).mean((1, 2)),
                        spatial,
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "density_pct",
            "model",
            "stratum",
            "range",
            "samples",
            "stations_or_pairs",
            "macro_rmse",
            "mae",
            "bias",
            "p95_abs",
        ],
    )
    print(table.query("density_pct==20 and stratum=='all'").to_string(index=False))
    table.to_csv(dst / "spatial.csv", index=False, float_format="%.6f")
    stations = pd.DataFrame(maps, index=f.station).dropna()
    assert len(stations) == 211
    stations.sort_values("space", ascending=False).to_csv(
        dst / "station_rmse.csv", float_format="%.5f"
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, (kind, title, labels) in zip(
        axes,
        [
            (
                "distance_km",
                "最近有效站距离 (km)",
                ["<25", "25–50", "50–100", "100–200", "≥200"],
            ),
            (
                "height_gap_m",
                "与最近有效站的高差 (m)",
                ["<300", "300–500", "500–1000", "≥1000"],
            ),
            ("season", "起报季节", ["冬", "春", "夏", "秋"]),
        ],
    ):
        for k, label, color in zip(
            ["xgb_zwd", "kriging_h", "hybrid", "space"],
            ["XGBoost-ZWD", "Kriging-H", "Hybrid", "Space"],
            ["#D87729", "#8954AC", "#4281B9", "#006956"],
        ):
            part = table[
                (table.density_pct == 20) & (table.stratum == kind) & (table.model == k)
            ]
            ax.plot(
                labels,
                part.macro_rmse,
                marker="o",
                label=label,
                color=color,
                lw=2.6 if k == "space" else 1.5,
            )
        ax.set(xlabel=title, ylabel="站宏 RMSE (mm)")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(
        "当前场重建误差  |  2019 年开发集 · 20% 条件站布局  |  各组单独计算，纵轴刻度不同",
        fontsize=14,
    )
    fig.savefig(dst / "strata.png", dpi=160)
    plt.close(fig)
    ci = []
    for a, b in [("space", b) for b in errors if b != "space"] + [
        ("tp", "xgb_tp"),
        ("joint", "xgb_zwd"),
    ]:
        diff = maps[a] - maps[b]
        ci.append(
            [
                a,
                b,
                np.nanmean(diff),
                int((diff < 0).sum()),
                int(np.isfinite(diff).sum()),
                *np.percentile(reps[a] - reps[b], [2.5, 97.5], axis=1).T.flatten(),
            ]
        )
    pd.DataFrame(
        ci,
        columns=[
            "model",
            "reference",
            "delta",
            "wins",
            "n",
            "time_lo",
            "time_hi",
            "space_lo",
            "space_hi",
        ],
    ).to_csv(dst / "spatial_ci.csv", index=False, float_format="%.6f")
    fig, axs = plt.subplots(1, 3, figsize=(13, 6), layout="constrained")
    for ax, (title, val) in zip(
        axs,
        [
            ("Space 当前场 RMSE", maps["space"]),
            ("相对 XGBoost-ZWD 的降幅", maps["xgb_zwd"] - maps["space"]),
            ("相对 Hybrid 的降幅", maps["hybrid"] - maps["space"]),
        ],
    ):
        diff = "降幅" in title
        im = ax.scatter(
            f.lon,
            f.lat,
            c=val,
            s=22,
            cmap="RdBu" if diff else "viridis",
            norm=TwoSlopeNorm(0, -3, 3) if diff else None,
            edgecolor="white",
            linewidth=0.25,
        )
        ax.set(xlabel="经度 (°)", ylabel="纬度 (°)", title=title)
        ax.set_aspect(1.25)
        ax.grid(alpha=0.16)
        fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            label="mm",
            shrink=0.84,
            extend="both" if diff else "neither",
        )
    fig.suptitle(
        "2019  ·  20% 条件站布局  |  211 个有效开发站  |  降幅图蓝色表示 Space 误差更小",
        fontsize=15,
    )
    fig.savefig(dst / "spatial.png", dpi=170)


if __name__ == "__main__":
    import sys

    with threadpool_limits(3):
        if "--cached" not in sys.argv:
            replay()
        compare()
