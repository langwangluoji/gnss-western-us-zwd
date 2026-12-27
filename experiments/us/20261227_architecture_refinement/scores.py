"""Paired 2019 scores from saved prediction errors in mm. No Torch or model import."""

import argparse
import os
from pathlib import Path
import re
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "20261225_field_learning"
sys.path.insert(0, str(FIELD))
from dev_statistics import dev_data, direct, get, SEEDS
from domain import GF, digest, dump, read, table
from resampling import Blocks, Macro, ENDPOINTS, stats

WORK = GF / "architecture_refinement"
DATA = GF / "data_v1"
CONTRACT = GF / "tongji_v3/formal_01/contract.json"
EDGES = {"distance_km": [25, 75, 150, 250], "height_m": [500, 1500],
         "relief_m": [100, 300], "slope": [.005, .02], "coast_km": [50, 200]}


def support(q, g, groups, reports):
    """At each query, count each physical group once at its nearest reporting code."""
    xy = (g[None, :, :2].astype(float) - q[:, None, :2]) * 1000
    d = np.linalg.norm(xy, axis=-1)
    nearest = np.full((len(reports), len(q)), np.inf)
    concentration = np.full_like(nearest, np.nan)
    row = np.arange(len(q))[:, None]
    for t, active in enumerate(reports):
        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        nearest[t] = d[:, ids].min(1)
        labels, count = np.unique(groups[ids], return_counts=True)
        if len(labels) < 8:
            continue
        ranked = ids[np.argsort(d[:, ids], axis=1, kind="stable")]
        keep = np.ones_like(ranked, dtype=bool)
        for label in labels[count > 1]:
            hit = groups[ranked] == label
            keep &= ~(hit & (hit.cumsum(1) > 1))
        idx = ranked[keep].reshape(len(q), len(labels))[:, :8]
        length = d[row, idx, None]
        direction = xy[row, idx] / np.where(length > 0, length, np.nan)
        concentration[t] = np.linalg.norm(direction.mean(1), axis=1)
    return nearest, concentration


def bins(ts, q, layouts):
    split = read(CONTRACT)["split"]
    start = int(np.load(DATA / "hours.npy")[0])
    z = np.load(DATA / "train.npy", mmap_mode="r")
    with np.load(DATA / "geometry.npz") as geo:
        train, groups = geo["train"], geo["train_groups"]
    assert len(split["fit"]) == 908 and len(np.unique(groups[split["fit"]])) == 891
    assert ts.min() >= max(start, 429528) and ts.max() + 6 < 438288
    months = ts.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    for layout in layouts:
        ids = np.asarray(split["layouts"][layout])
        assert np.isin(ids, split["fit"]).all() and len(ids) in (91, 182, 363)
        reports = np.isfinite(z[(ts - start)[:, None], ids, 0])
        dist, bearing = support(q, train[ids], groups[ids], reports)
        fields = dict(distance_km=dist, height_m=q[:, 2] * 3000, relief_m=q[:, 5] * 500,
                      slope=np.linalg.norm(q[:, 3:5], axis=1) / 10, coast_km=q[:, 7] * 500)
        yield dict(month=months[:, None], block14=((ts // 24 - ts.min() // 24) // 14)[:, None],
                   one_sided=np.where(np.isfinite(bearing), bearing >= .7, -1),
                   **{k: np.where(np.isfinite(x), np.digitize(x, EDGES[k]), -1)
                      for k, x in fields.items()})


def details(e, pairs):
    x = e[..., 0]
    v = x[np.isfinite(x)]
    absolute = np.abs(v)
    i, j = pairs
    spatial = x[:, i] - x[:, j]
    inc = np.diff(e, axis=-1)
    return dict(n=len(v), sites=np.isfinite(x).any(0).sum(), micro=np.sqrt(np.mean(v**2)),
                mae=absolute.mean(), bias=v.mean(), p90=np.quantile(absolute, .9),
                p95=np.quantile(absolute, .95), spatial=np.sqrt(np.nanmean(spatial**2)),
                spatial_n=np.isfinite(spatial).sum(), increment=np.sqrt(np.nanmean(inc**2)),
                increment_n=np.isfinite(inc).sum())


def strata(x, fields):
    for key, field in fields.items():
        for level in np.unique(field):
            ok = np.isfinite(x) & (field == level)
            n = ok.sum(0)
            if n.any():
                ss = np.square(np.where(ok, x, 0), dtype=np.float64).sum(0)
                yield dict(group=key, bin=level, n=n.sum(), sites=(n > 0).sum(),
                           macro=np.sqrt(ss[n > 0] / n[n > 0]).mean())


def errors(tag, seed, ts, layouts, observed):
    if tag == "111":
        e, sha = get(tag, seed, ts, layouts)
    else:
        path = WORK / f"{tag}_{seed}/errors.npz"
        sha = digest(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["origins"], ts)
            np.testing.assert_array_equal(f["layouts"], layouts)
            e = f["errors"]
    if e.shape != (len(layouts), *observed.shape) or np.isinf(e).any() or not (
            np.isfinite(e) == observed[None]).all():
        raise ValueError(f"Inconsistent error support for {tag}_{seed}")
    return e, sha


def intervals(panel):
    rows = []
    others = [k for k in panel if k != "111"]
    for j in (0, 6, 7):
        for mode, label in enumerate(("two_way", "time")):
            changes = {k + "-111": (panel[k] - panel["111"])[:, mode, j]
                       for k in others or ["111"]}
            primary = j == mode == 0 and bool(others)
            rows.append(stats(changes, simultaneous=list(changes) if primary else None)
                        .assign(density=20, endpoint=ENDPOINTS[j], sampling=label))
    return pd.concat(rows, ignore_index=True)


def evaluate(tags, out):
    if not (out.resolve().is_relative_to(WORK.resolve()) or out.resolve().is_relative_to(HERE)):
        raise ValueError("Choose a new study output directory")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", tag) for tag in tags):
        raise ValueError("Expected model names")
    ts, q, y, layouts = dev_data()
    observed = np.isfinite(y)
    block = Blocks(ts, q)
    macro = Macro(block, observed, 1)
    fields = list(bins(ts, q, layouts))
    groups = pd.read_csv(DATA / "split.csv").query("role == 'dev'").physical_group.to_numpy()
    u, v = np.triu_indices(len(q), 1)
    keep = (groups[u] != groups[v]) & (np.linalg.norm(q[u, :2] - q[v, :2], axis=1) <= .15)
    pairs = u[keep], v[keep]
    panel, hashes, detail, grouped = {}, {}, [], []
    for tag in dict.fromkeys(["111", *tags]):
        bootstrap = []
        for seed in SEEDS:
            e, hashes[f"{tag}_{seed}"] = errors(tag, seed, ts, layouts, observed)
            for layout, err, row, bins_for_layout in zip(layouts, e, direct(e), fields):
                density = round(float(layout.split("_")[-1]) * 100)
                hdr = dict(model=tag, layout=layout, density=density, seed=seed)
                detail.append(dict(**hdr, **dict(zip(ENDPOINTS, row)), **details(err.astype(float), pairs)))
                grouped.extend(dict(**hdr, **r) for r in strata(err[..., 0], bins_for_layout))
                if density == 20:
                    b = macro.evaluate(err)[:, :, 0]
                    np.testing.assert_allclose(b[0, 0], row, atol=1e-9, rtol=0)
                    bootstrap.append(b)
        assert len(bootstrap) == 6
        panel[tag] = np.mean(bootstrap, axis=0)
    frame = pd.DataFrame(detail)
    expected = pd.read_csv(FIELD / "development_detail.csv", dtype={"model": str})
    keys = ["model", "layout", "seed"]
    actual = frame[frame.model == "111"].sort_values(keys)
    reference = expected[expected.model == "111"].sort_values(keys)
    np.testing.assert_array_equal(actual[keys].values, reference[keys].values)
    np.testing.assert_allclose(actual[ENDPOINTS], reference[ENDPOINTS], atol=1e-8, rtol=0)
    by_seed = frame.drop(columns="layout").groupby(["model", "density", "seed"]).mean()
    means = by_seed.groupby(["model", "density"]).mean()
    for seed in SEEDS:
        for k in ("now", "future"):
            means[f"{k}{seed}"] = by_seed.xs(seed, level="seed")[k]
    ci = intervals(panel)
    tables = {"detail": frame, "means": means.reset_index(), "ci": ci,
              "strata": pd.DataFrame(grouped)}
    for name, frame in tables.items():
        table(out / f"{name}.csv", frame)
    dump(out / "scores.json", dict(blocks=block.records(), errors=hashes, data=digest(CONTRACT),
         program=digest(Path(__file__)), inputs={f: digest(FIELD / f) for f in
         ("dev_statistics.py", "resampling.py", "development_detail.csv")},
         tables={k: digest(out / f"{k}.csv") for k in tables}, edges=EDGES,
         strata="Issue time, left-closed bins numbered from 0. Month 1-12. -1 unavailable. "
                "one_sided=1 when mean unit bearing length >=0.7 for nearest 8 reporting physical groups.",
         scores="Prediction minus observation (mm). 0 h unless specified. Spatial pairs across distinct "
                "groups <=150 km. Increment across adjacent leads. Equal weights per layout and seed.",
         primary="Two-way 182-code 0 h max-|t| family over supplied candidates minus 111. "
                 "Other intervals are pointwise. 111 alone checks replay only."))
    print(means[["now", "future", "now17", "now42"]].to_string())
    print(ci.query("sampling == 'two_way'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.tags, args.out)
