"""Native western reference-only check for the kernel and correction screens."""

import gc
import numpy as np
import pandas as pd
from frames import BASE, LOCAL, timetable, utc, digest, read, table, save
from domain import HIST, inputs, STORE
from wide import west_calibrate

NATIVE = LOCAL / "west"
BEGIN = utc("2023-12-01")
END = utc("2025-01-01")


def original():
    graph = inputs()
    g, test, group = west_calibrate()
    times = timetable(utc("2024-01-01"), END)
    with np.load(HIST / "series/references.npz") as s:
        b = utc("2021-01-01")
        z = (
            s["hourly"]
            .transpose(0, 2, 1)
            .reshape(-1, len(g))[BEGIN - b : END - b]
            .copy()
        )
    assert max(times) + 6 < END
    np.testing.assert_array_equal(test, z[times - BEGIN])
    np.testing.assert_array_equal(z[len(z) - 31 * 24 :], graph["z"][: 31 * 24])
    return g, z, group, times


def mask(g, z, group, times, fold):
    idx = np.flatnonzero(group == fold)
    masked = z.copy()
    masked[:, idx] = np.nan
    usable = np.flatnonzero(np.isfinite(masked[times - BEGIN]).sum(-1) >= 24)
    probe = dict(
        q=g[idx].astype("f4"), g=g.astype("f4"), z=masked, ts=times[usable], start=BEGIN
    )
    assert (np.diff(probe["ts"]) > 0).all()
    return probe, usable, idx


def verify_issue(seed, device="cuda"):
    from predict import load, infer

    if (STORE / "verification").exists():
        raise ValueError("Past release.")
    model, weights = load("full_relative", seed, device)
    g, z, group, times = original()
    p = np.full((len(times), len(g), 7), np.nan, "f4")
    for f in range(8):
        sample, a, b = mask(g, z, group, times, f)
        forecast = infer(model, "full_relative", sample, device=device, bsize=6)[0]
        assert np.isfinite(forecast).all() and not np.isfinite(sample["z"][:, b]).any()
        p[np.ix_(a, b)] = forecast
        print("western reference fold", seed, f, len(b), len(a), flush=True)
        gc.collect()
    file = NATIVE / f"native_{seed}.npz"
    prediction = STORE / "predicted" / f"full_relative_{seed}.npz"
    issued = read(prediction.with_suffix(".json"))
    assert issued["weights"] == weights and digest(prediction) == issued["data"]
    return dict(
        seed=seed,
        weights=weights,
        cv=save(file, cv=p, ts=times),
        device=device,
        test=issued["data"],
        program=digest(BASE / "western_inputs.py"),
    )


if __name__ == "__main__":
    table(BASE / "native_index.csv", pd.DataFrame([verify_issue(s) for s in (17, 42)]))
