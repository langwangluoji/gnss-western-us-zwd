"""Rank templates built from the existing 2019 error law; no assessment observations."""

import json

import numpy as np
import pandas as pd
import torch
from compare import windows
from daily import HERE, LAYOUTS, dump, sha
from forecast import Model, model_version
from probability import GRID, LAW, read
from separation import stored
from state import CAL, get

SEEDS = (20261224, 20261225, 20261226)
LAGS = (1, 2, 7, 14, 30, 60)
FILE = LAW / "temporal_ranks.npz"


def template(errors, seeds=SEEDS):
    assert errors.ndim == 2 and errors.shape[1] == 90 and np.isfinite(errors).all()
    grid = np.arange(len(GRID))
    samples = {"shared": np.broadcast_to(grid[:, None], (len(grid), 90))}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        index = rng.choice(len(errors), size=len(grid), replace=False)
        # The standardized point error distribution varies by lead.
        index0 = np.argsort(errors[index], axis=0, kind="stable")
        samples["historical_" + str(seed)] = np.argsort(index0, axis=0)
        samples["shuffled_" + str(seed)] = np.stack(
            [rng.permutation(grid) for _ in range(90)], 1
        )
    return {k: v.astype("u1") for k, v in samples.items()}


def ranked(template, law):
    q = law["q"][:90].T
    r = np.asarray(template)
    assert q.shape == r.shape == (199, 90) and r.dtype.kind in "iu"
    assert np.all(np.sort(r, axis=0) == np.arange(199)[:, None])
    return np.take_along_axis(q, r, axis=0)


def main():
    torch.set_num_threads(3)
    record = json.loads((HERE / "calibration.json").read_bytes())
    assert record["model"] == model_version()
    model = Model()
    slopes = []
    law = read("split")
    for key in LAYOUTS:
        f = get(CAL, key)
        y = f.pop("labels")
        f.update(stored(CAL, key))
        use = np.isfinite(y).sum(0) >= 180
        v = model.core(f)[:, use]
        u = (windows(y)[:, use] - v) / windows(f["scale"])[:, use]
        keep = np.isfinite(u).all(-1)
        assert keep.sum() == next(
            r["complete"] for r in record["samples"] if r["layout"] == key
        )
        slopes.append(u[keep])
    errors = np.concatenate(slopes)
    assert len(errors) == sum(v["complete"] for v in record["samples"])
    paths = template(errors)
    rows = []

    def acf(role, x):
        z = (x - x.mean(0)) / x.std(0)
        for lag in LAGS:
            rows.append(
                dict(
                    role=role,
                    lag=lag,
                    members=len(z),
                    correlation=(z[:, lag:] * z[:, :-lag]).mean(),
                )
            )

    acf("calibration", errors.astype("f8"))
    for k, index in paths.items():
        a = ranked(index, law)
        np.testing.assert_array_equal(np.sort(a, axis=0), law["q"][:90].T)
        acf(k, a)
    np.savez(FILE, **paths)
    pd.DataFrame(rows).to_csv(
        HERE / "temporal_lags.csv", index=False, float_format="%.9f"
    )
    dump(
        dict(
            draws=len(GRID),
            seeds=SEEDS,
            complete=len(errors),
            sha256=sha(FILE),
            plan=sha(HERE / "dependence_plan.json"),
            source=sha(HERE / "dependence.py"),
            calibration=sha(HERE / "calibration.json"),
        ),
        HERE / "dependence_fit.json",
    )
    print("templates", len(paths), "complete", len(errors))
    print(
        pd.DataFrame(rows)
        .pivot(index="role", columns="lag", values="correlation")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
