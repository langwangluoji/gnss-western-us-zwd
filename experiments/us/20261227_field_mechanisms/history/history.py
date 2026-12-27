"""Diagnostic of fixed history pathways on the western development set."""

# ruff: noqa: E402
from pathlib import Path
import sys
import argparse

HERE = Path(__file__).resolve().parent
SP = HERE.parent / "spatial"
sys.path.insert(0, str(SP))
from paired import (
    GF,
    SOURCE,
    panel,
    Blocks,
    get,
    stats,
    time_sum,
    digest,
    read,
    table,
    dump,
)
import numpy as np
import pandas as pd

P = read(HERE / "plan.json")
MODELS = [P["baseline"], *P["comparators"]]


def groupings():
    """No access to the verification series. Use the scheduled geometry."""
    base = GF / "data_v1"
    c = read(GF / "tongji_v3/formal_01/contract.json")
    train = np.load(base / "train.npy", mmap_mode="r")
    geom = np.load(base / "geometry.npz")
    ts = np.asarray(c["origins"])
    t = ts - np.load(base / "hours.npy")[0]
    q = geom["dev"][:, :2].astype(float)
    assert len(q) == 223 and len(t) == 180 and t.min() >= 6
    layouts = []
    d0 = []
    v6 = []
    for key, ids in c["split"]["layouts"].items():
        if len(ids) != P["reference_codes"]:
            continue
        assert set(ids) <= set(c["split"]["fit"])
        layouts.append(key)
        g = geom["train"][ids, :2].astype(float)
        d = np.linalg.norm(q[:, None, :] - g[None, :, :], axis=2) * 1000
        now = train[t[:, None], ids, 0].astype(float)
        lag = train[t[:, None] - 6, ids, 0].astype(float)
        rank = np.argsort(d, axis=1, kind="stable")
        d0.append(np.where(np.isfinite(now[:, None]), d[None], np.inf).min(2))
        use = np.isfinite(now) & np.isfinite(lag)
        assert use.sum(1).min() >= 8
        selected = use[:, rank].cumsum(axis=2) <= 8
        selected &= use[:, rank]
        assert np.all(selected.sum(2) == 8)
        diff = np.abs(now - lag)[:, rank][selected].reshape(len(ts), len(q), 8)
        v6.append(np.median(diff, axis=2))
    d0, v6 = np.array(d0), np.array(v6)
    assert d0.shape == v6.shape == (3, 180, 223)
    assert np.isfinite(d0).all() and np.isfinite(v6).all()
    return ts, layouts, d0, v6, float(np.median(v6))


def one(err, mask, blocks):
    n = blocks.B @ time_sum(mask, blocks.t)
    w = blocks.station * (n > 0)
    weights = (w / np.maximum(w.sum(1, keepdims=True), 1)) / np.sqrt(np.maximum(n, 1))
    positions = mask.sum(0) > 0
    rows = []
    for e in err:
        assert np.isfinite(e[mask]).all()
        ss = np.where(mask, e, 0.0).astype(float) ** 2
        out = np.einsum("ds,ds->d", weights, np.sqrt(blocks.B @ time_sum(ss, blocks.t)))
        out[w.sum(1) == 0] = np.nan
        direct = np.sqrt(ss.sum(0)[positions] / mask.sum(0)[positions]).mean()
        np.testing.assert_allclose(direct, out[0], rtol=0, atol=1e-10)
        rows.append(out)
    return np.stack(rows)


def main(write):
    times, names, d, v, cut = groupings()
    ts, q, truth, labels, keep, valid, density = panel()
    np.testing.assert_array_equal(times, ts)
    ix = np.flatnonzero(density == P["reference_codes"])
    np.testing.assert_array_equal(names, np.asarray(labels)[ix])
    blocks = Blocks(ts, q)
    meta = dict(
        plan=digest(HERE / "plan.json"),
        shift_cut_mm=cut,
        threshold_n=v.size,
        representatives=len(keep),
        trajectories=int(valid.sum()),
        bootstrap=blocks.records(),
        source={
            str(p.name): digest(p)
            for p in [
                SP / "paired.py",
                SP / "plan.json",
                SOURCE / "dev_statistics.py",
                SOURCE / "resampling.py",
                SOURCE / "pathway.py",
                GF / "data_v1/train.npy",
                GF / "data_v1/geometry.npz",
            ]
        },
        fits={},
    )
    meta["source"]["spatial_plan.json"] = meta["source"].pop("plan.json")
    masks = {
        "all": np.ones_like(d, dtype=bool),
        "low": v < cut,
        "high": v >= cut,
        "near": d < 50,
        "far": d >= 50,
    }
    errors = []
    tags = []
    for model in MODELS:
        for seed in P["seeds"]:
            e, sha = get(model, seed, ts, labels)
            assert (np.isfinite(e) == np.isfinite(truth)[None]).all()
            errors.append(e[ix][:, :, keep])
            tags.append((model, seed))
            meta["fits"][f"{model}_{seed}"] = sha
    errors = np.stack(errors)
    results = []
    comparisons = {}
    for h in P["leads"]:
        full = {}
        for key, mask in masks.items():
            per_layout = []
            for j, name in enumerate(names):
                use = valid & mask[j][:, keep]
                sel = one(errors[:, j, :, :, h], use, blocks)
                per_layout.append(sel)
                for (model, seed), s in zip(tags, sel, strict=True):
                    results.append(
                        dict(
                            h=h,
                            group=key,
                            layout=name,
                            model=model,
                            seed=seed,
                            issues=int(use.any(1).sum()),
                            sites=int(use.any(0).sum()),
                            records=int(use.sum()),
                            km=d[j][:, keep][use].mean(),
                            change=v[j][:, keep][use].mean(),
                            rmse=s[0],
                        )
                    )
            grouped = np.mean(per_layout, axis=0).reshape(len(MODELS), 2, -1)
            full[key] = grouped[1:] - grouped[:1]
        full["high-low"] = full["high"] - full["low"]
        full["far-near"] = full["far"] - full["near"]
        for key, x in full.items():
            for model, draws in zip(MODELS[1:], x, strict=True):
                comparisons[f"{model}/h{h}/{key}"] = draws
    assert len(comparisons) == 56
    ci = stats(
        {k: v.mean(0) for k, v in comparisons.items()}, simultaneous=list(comparisons)
    )
    ci["s17"] = [x[0, 0] for x in comparisons.values()]
    ci["s42"] = [x[1, 0] for x in comparisons.values()]
    detail = pd.DataFrame(results)
    means = detail.groupby(["model", "h", "group"], as_index=False)[
        ["sites", "records", "km", "change", "rmse"]
    ].mean()
    baseline = pd.read_csv(SP / "matched.csv", dtype={"model": str}).query(
        "model=='111' and refs==182 and h in [0,6]"
    )
    np.testing.assert_allclose(
        means.query("model=='111' and group=='all'").rmse, baseline.rmse, rtol=1e-9
    )
    print("Change threshold", cut)
    print(ci[["name", "estimate", "sim_lo", "sim_hi"]].round(4).to_string(index=False))
    if write:
        for file, df in [("scores", means), ("effects", ci), ("members", detail)]:
            table(HERE / f"{file}.csv", df)
        dump(HERE / "checks.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
