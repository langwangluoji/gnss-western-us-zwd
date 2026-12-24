"""Calibrate the supplementary tests on out-of-year forecasts in the reference pool."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from archive_design import DOMAINS, RAW, HERE, dump, sha
from calibration_folds import HISTORY, frame, checked, path, FOLDS
from choose_calendar import read, window, create
from contrast_state import (
    UNIT,
    precompute,
    deviations,
    weight,
    ridge,
    fit_variance,
    estimate_mean,
)
from compare import windows
from verification import save_table

PARAMETERS = RAW / "amplitudes.json"
CHOICE = HERE / "contrast_fit.json"
PERIOD = HISTORY[1:]


def examples(job):
    reg, y, w = job
    assert y in PERIOD
    checked(reg, y)
    with np.load(path(reg, y)) as saved:
        d = dict(saved)
    keep = []
    groups = []
    for k in range(FOLDS):
        (z, _, r, q, o, cut), labels = frame(reg, y, k)
        a = k * len(q)
        cols = slice(a, a + len(q))
        np.testing.assert_array_equal(q.station.values, d["names"][cols])
        np.testing.assert_equal(labels, d["labels"][:, cols])
        u = precompute(z, r, q, o, cut, reg, d["table"][:, cols])
        keep.append(u)
        groups.extend([k] * len(q))
    x, variance, f = [np.concatenate(pieces, axis=1) for pieces in zip(*keep)]
    np.testing.assert_allclose(x, d["adaptive"], atol=1.0e-7)
    late = window(d, 31, 90)
    full = np.isfinite(windows(d["labels"])[..., 30:]).all(-1)
    ok = late.keep & full & (full.sum(0)[None] >= 30)
    error = (late.y - late.table @ w) / late.sd
    allcols = np.concatenate([x[..., 3:], error[..., None]], axis=-1)
    centered, paired = deviations(allcols, ok, np.asarray(groups))
    n = weight(ok)
    nw = weight(paired)
    report = dict(
        region=reg,
        year=y,
        sites=int(ok.any(0).sum()),
        starts=int(ok.sum()),
        paired=int(paired.sum()),
        reference_rmse=float(np.sqrt(np.sum(n * (error * late.sd) ** 2))),
        common_second_moment=float(np.sum(n * error**2)),
        centered_second_moment=float(np.sum(nw * centered[..., -1] ** 2)),
    )
    data = dict(
        x=x[ok],
        v=variance[ok],
        f=f[ok],
        sd=late.sd[ok],
        y=error[ok],
        w=n[ok],
        dx=centered[paired, :3],
        dy=centered[paired, -1],
        dw=nw[paired],
    )
    return data, report


def pool(datasets):
    return {
        k: np.concatenate([a[k] for a in datasets], 0)
        / (len(datasets) if k in ("w", "dw") else 1.0)
        for k in datasets[0]
    }


def learn(d, original):
    x, y, w = d["x"], d["y"], d["w"]
    beta = dict(
        scaled=ridge(x, y, w).tolist(),
        common=ridge(x[:, :3], y, w).tolist(),
        within=ridge(d["dx"], d["dy"], d["dw"]).tolist(),
        original=original,
    )
    pred = estimate_mean(x, beta)
    beta["rms"] = {k: float(np.sqrt(w @ (d["sd"] * pred[k]) ** 2)) for k in UNIT}
    assert min(beta["rms"].values()) > 1.0e-6
    beta["variance"] = fit_variance(d["f"], d["v"], y, w)
    return beta


def identity():
    return {
        k: sha(HERE / k)
        for k in [
            "decision.json",
            "contrast_plan.json",
            "contrast_state.py",
            "contrast_fit.py",
            "development_arrays.json",
        ]
    }


def fit(workers=3):
    raw = read()
    jobs = []
    for y in PERIOD:
        w, _ = create([t for t in HISTORY if t < y])
        jobs.extend((reg, y, w) for reg in DOMAINS)
    data = []
    stats = []
    with ProcessPoolExecutor(workers) as pool_:
        for row, info in pool_.map(examples, jobs):
            print(
                info["region"], info["year"], info["starts"], info["paired"], flush=True
            )
            data.append(row)
            stats.append(info)
    d = pool(data)
    model = learn(d, raw["response"]["adaptive"][-1])
    if PARAMETERS.exists():
        assert json.loads(PARAMETERS.read_bytes()) == model
    else:
        dump(model, PARAMETERS)
    table = save_table(pd.DataFrame(stats), "contrast_support", HERE)
    meta = dict(
        through=2016,
        epochs=PERIOD,
        inputs=identity(),
        support=sha(table),
        direction_rms_mm=model["rms"],
        cases=len(d["y"]),
        paired=len(d["dy"]),
        parameters=sha(PARAMETERS),
    )
    dump(meta, CHOICE)
    print(meta)
    print("Within coefficients", model["within"], "scaled", model["scaled"], flush=True)


def load():
    data = json.loads(CHOICE.read_bytes())
    assert data["through"] == 2016 and data["inputs"] == identity()
    assert (
        sha(PARAMETERS) == data["parameters"]
        and sha(HERE / "contrast_support.csv") == data["support"]
    )
    return json.loads(PARAMETERS.read_bytes())


if __name__ == "__main__":
    fit()
