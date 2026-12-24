"""Freeze the post-selection 2019 predictive error laws on CAS development stations."""

import time

import numpy as np
import pandas as pd
import torch
from background import evaluation_set
from compare import windows
from daily import HERE, LAYOUTS, dump, sha
from forecast import Model, model_version
from probability import GRID, LAW, LEVELS, NAMES
from separation import stored
from spec import PROB
from state import CAL, get, source


def fit(res, sc):
    rms = []
    qs = []
    counts = []
    for key, (a, b) in NAMES.items():
        x = res[..., a - 1 : b].mean(-1, dtype="f8") / sc[..., a - 1 : b].mean(
            -1, dtype="f8"
        )
        valid = x[np.isfinite(x)]
        assert len(valid) > 100
        counts.append(len(valid))
        rms.append(np.sqrt(np.mean(valid**2)))
        qs.append(np.quantile(valid, GRID))
    complete = np.isfinite(res).all(-1)
    u = res[complete] / sc[complete] / np.array(rms[:90])
    path = np.quantile(np.max(np.abs(u), axis=1), LEVELS / 100.0)
    return dict(
        n=np.array(counts),
        rms=np.asarray(rms),
        q=np.stack(qs),
        path=path,
        labels=np.array(list(NAMES)),
    )


def main():
    t = time.monotonic()
    torch.set_num_threads(3)
    LAW.mkdir(exist_ok=True, parents=True)
    model = Model()
    parts = []
    errors = {k: [] for k in PROB}
    samples = []
    for key in LAYOUTS:
        f = get(CAL, key)
        labels = f.pop("labels")
        f.update(stored(CAL, key))
        r, z, h = source("cas", key, CAL)
        _, _, q, _ = evaluation_set(CAL, key)
        assert (q.station.values == f["stations"]).all()
        end = int(f["orig"][-1]) + 1
        mask = np.isfinite(labels).sum(0) >= 180
        truth = windows(labels)[:, mask, :].copy()
        for name, v in model.results(f, z[:end], h[:end], r, q, PROB, 2017):
            errors[name].append(truth - v[:, mask, :])
        parts.append(windows(f["scale"])[:, mask, :].copy())
        samples.append(
            dict(
                layout=key,
                stations=int(mask.sum()),
                origins=len(truth),
                complete=int(np.isfinite(truth).all(-1).sum()),
            )
        )
        print(samples[-1], flush=True)
    sc = np.concatenate(parts, axis=0)
    rows = []
    paths = []
    for name in PROB:
        params = fit(np.concatenate(errors[name], axis=0), sc)
        dest = LAW / (name + ".npz")
        np.savez(dest, **params)
        paths.append(
            dict(model=name, sha256=sha(dest), path_thresholds=params["path"].tolist())
        )
        for key, n, s, q in zip(
            params["labels"], params["n"], params["rms"], params["q"]
        ):
            rows.append(
                dict(
                    model=name,
                    endpoint=key,
                    n=int(n),
                    rms=s,
                    median=q[99],
                    lo90=q[9],
                    hi90=q[189],
                )
            )
        print(
            name,
            params["rms"][[0, 1, 29, 89, -4]],
            params["path"],
            round(time.monotonic() - t, 2),
            flush=True,
        )
    pd.DataFrame(rows).to_csv(
        HERE / "calibration.csv", index=False, float_format="%.8f"
    )
    dump(
        dict(
            calibration_year=CAL,
            group="CAS development",
            samples=samples,
            parameters=paths,
            model=model_version(),
        ),
        HERE / "calibration.json",
    )


if __name__ == "__main__":
    main()
