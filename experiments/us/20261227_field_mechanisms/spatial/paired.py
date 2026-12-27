"""Paired lead and density contrasts on the development panel. Run with -B."""

# ruff: noqa: E402
# Set BLAS thread counts and point to the original scorer before importing it.

import os
import sys
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import argparse
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "20261225_field_learning"
sys.path.insert(0, str(SOURCE))
from dev_statistics import dev_data, get
from domain import GF, digest, dump, read, table
from resampling import Blocks, FACTORIAL, factorial, stats, time_sum

PLAN = read(HERE / "plan.json")
F = PLAN["factorial"]


def panel():
    ts, q, y, labels = dev_data()
    metadata = pd.read_csv(GF / "data_v1/split.csv", dtype={"station": str})
    rows = metadata.loc[metadata.role == "dev"].reset_index(drop=True)
    np.testing.assert_allclose(q[:, 2] * 3000, rows.height, atol=0.001)
    rows["n"] = np.isfinite(y).all(-1).sum(0)
    unique = (
        rows.loc[rows.n >= 120]
        .sort_values(["n", "station"], ascending=[False, True])
        .drop_duplicates("physical_group")
        .sort_index()
    )
    keep = unique.index.to_numpy()
    valid = np.isfinite(y[:, keep]).all(-1)
    assert len(keep) == 177 and np.all(valid.sum(0) >= 120)
    density = np.asarray([round(908 * float(label.split("_")[-1])) for label in labels])
    # Compare to the membership lists, including entries missed on individual dates.
    layouts = read(GF / "tongji_v3/formal_01/contract.json")["split"]["layouts"]
    np.testing.assert_array_equal(density, [len(layouts[k]) for k in labels])
    assert set(density) == set(F["references"])
    assert all((density == n).sum() == F["layouts_per_density"] for n in density)
    return ts, q[keep].astype(float), y, labels, keep, valid, density


def rmse_draws(errors, valid, blocks, weights):
    """[issue,station,lead] -> [original + draws,lead]."""
    out = []
    for err in errors.transpose(2, 0, 1):
        ss = time_sum(np.where(valid, err, 0.0).astype(float) ** 2, blocks.t)
        part = np.sqrt(blocks.B @ ss)
        value = np.einsum("ds,ds->d", weights, part)
        # Independently compute the unresampled station mean on the matched mask.
        check = np.sqrt(
            np.nanmean(np.where(valid, err, np.nan).astype(float) ** 2, axis=0)
        ).mean()
        np.testing.assert_allclose(value[0], check, atol=1e-10, rtol=0)
        out.append(value)
    return np.stack(out, axis=1)


def score(ts, q, y, labels, keep, valid, density):
    blocks = Blocks(ts, q)
    count = blocks.B @ time_sum(valid, blocks.t)
    mult = blocks.station * (count > 0)
    weights = (mult / mult.sum(1, keepdims=True)) / np.sqrt(np.maximum(count, 1))
    meta = dict(
        bootstrap=blocks.records(),
        issues=len(ts),
        stations=len(keep),
        trajectories=int(valid.sum()),
        sha256={},
        plan=digest(HERE / "plan.json"),
        imports={
            k: digest(SOURCE / k)
            for k in (
                "dev_statistics.py",
                "catalog.py",
                "resampling.py",
                "domain.py",
                "network_profiles.csv",
            )
        },
        panel=hashlib.sha256(
            b"".join(np.ascontiguousarray(a).tobytes() for a in (ts, q, keep, valid, y))
        ).hexdigest(),
    )
    models = {}
    assert set(PLAN["models"]) == set(FACTORIAL)
    for model in PLAN["models"]:
        values = []
        for seed in PLAN["seeds"]:
            e, meta["sha256"][f"{model}_{seed}"] = get(model, seed, ts, labels)
            assert (np.isfinite(e) == np.isfinite(y)[None]).all()
            values.append(
                np.stack(
                    [rmse_draws(err[:, keep], valid, blocks, weights) for err in e]
                )
            )
        values = np.stack(values)
        models[model] = np.stack(
            [values[:, density == n].mean((0, 1)) for n in F["references"]]
        )
    return models, meta


def comparisons(models):
    """All vectors share [density,draw,lead]. Fit and layout weights are fixed."""
    m = models["111"]
    terms = {
        "G": m - models["011"],
        "Q": m - models["101"],
        "GxQ": sum(w * models[k] for k, w in factorial()["GQ"].items()),
    }
    spatial = {}
    shifts = {}
    means = []
    for j, n in enumerate(F["references"]):
        for k, v in models.items():
            for h in range(7):
                means.append(dict(model=k, refs=n, h=h, rmse=v[j, 0, h]))
                if k in F["deletions"]:
                    shifts[f"{k}/{n}/h{h}"] = 100 * (v[j, :, h] / m[j, :, h] - 1)
    for k, a in terms.items():
        for n, v in zip([*F["references"], "363-91"], [*a, a[-1] - a[0]], strict=True):
            for lab, value in [
                ("h0", v[:, 0]),
                ("h6", v[:, 6]),
                ("h6-h0", v[:, 6] - v[:, 0]),
            ]:
                spatial[f"{k}/{n}/{lab}"] = value
    assert len(shifts) == 84 and len(spatial) == 36
    intervals = stats(spatial, simultaneous=list(spatial))
    screen = stats(shifts, simultaneous=list(shifts))
    profiles = pd.read_csv(
        SOURCE / "network_profiles.csv", dtype={"model": str}
    ).set_index("model")
    gates = []
    for k in F["deletions"]:
        sel = screen.loc[screen.name.str.startswith(k + "/")]
        worst = sel.loc[sel.sim_hi.idxmax()]
        delta = profiles.loc[k, "tracked_flop"] - profiles.loc["111", "tracked_flop"]
        ok = bool(worst.sim_hi < F["margin_pct"])
        gates.append(
            dict(
                model=k,
                worst_bound_cell=worst["name"],
                max_upper_pct=worst.sim_hi,
                precision_pass=ok,
                tracked_flop_change=delta,
                recommend=bool(ok and delta < 0),
            )
        )
    return pd.DataFrame(means), intervals, screen, pd.DataFrame(gates)


def main(write):
    models, meta = score(*panel())
    means, intervals, screen, gates = comparisons(models)
    print(meta["stations"], meta["trajectories"], "matched site-issues")
    print(intervals[["name", "estimate", "sim_lo", "sim_hi"]].to_string(index=False))
    print(gates.to_string(index=False))
    if write:
        for file, frame in [
            ("matched", means),
            ("interactions", intervals),
            ("deletions_pct", screen),
            ("gate", gates),
        ]:
            table(HERE / f"{file}.csv", frame)
        dump(HERE / "inputs.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
