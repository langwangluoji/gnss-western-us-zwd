"""Separate persistence skill, increment prediction and error compensation."""

import numpy as np
import pandas as pd

from catalog import means
from domain import table
from resampling import Blocks, DRAWS, stats, time_sum, ratio

MODELS = (
    "continued",
    "111",
    "011",
    "101",
    "110",
    "still",
    "short",
    "inject",
    "delta_off",
    "attention",
    "wave",
    "trees",
)
PARTS = (
    "hold",
    "forecast",
    "gain",
    "alignment",
    "initial",
    "change_hold",
    "change_forecast",
    "change_gain",
)


def decomposition(blocks, y, p, k, min_count=120):
    """Return all bootstrap draws for a single lead, with the observed statistic first."""
    present = np.isfinite(y[:, :, k])
    paired = present & np.isfinite(y[:, :, 0])
    d = np.where(paired, y[:, :, k] - y[:, :, 0], 0.0)
    a = p[:, :, k] - p[:, :, 0]
    b = np.where(paired, p[:, :, 0] - y[:, :, 0], 0.0)
    B, A = blocks.B, blocks.station

    def resample(x, mask):
        return B @ time_sum(np.where(mask, x, 0.0), blocks.t)

    def panel(mask):
        count = B @ time_sum(mask, blocks.t)
        valid = (mask.sum(0) >= min_count)[None] & (count > 0)
        weights = valid * A

        def avg(x):
            den = np.where(count > 0, count, 1.0)
            return resample(x, mask) / den

        def root(x):
            return np.sqrt(avg(x * x))

        def macro(x):
            return ratio((x * weights).sum(1), weights.sum(1))

        return (
            root,
            avg,
            macro,
            dict(sites=int(valid[0].sum()), pairs=int(count[0, valid[0]].sum())),
        )

    root, avg, macro, n = panel(present)
    hold = macro(root(p[:, :, 0] - y[:, :, k]))
    forecast = macro(root(p[:, :, k] - y[:, :, k]))
    full = dict(hold=hold, forecast=forecast, loss=forecast - hold)
    root, avg, macro, n2 = panel(paired)
    rh = root(b - d)
    rf = root(b - d + a)
    denom = rh + rf
    # When both errors are zero the normalized improvement is defined to be zero.
    align = avg(a * (2 * d - a)) / np.where(denom > 0, denom, 1.0)
    initial = avg(-2 * a * b) / np.where(denom > 0, denom, 1.0)
    np.testing.assert_allclose(rh - rf, align + initial, rtol=1.0e-8, atol=1.0e-8)
    change0 = root(d)
    change1 = root(d - a)
    vals = (rh, rf, rh - rf, align, initial, change0, change1, change0 - change1)
    return n, full, n2, {name: macro(x) for name, x in zip(PARTS, vals)}


def evaluate(sample, y, lat, models=MODELS, reader=means, draws=DRAWS):
    blocks = Blocks(sample["ts"], sample["q"], draws=draws)
    parts = []
    results = []
    for tag in models:
        forecasts = [v.astype(float) for _, v in reader(tag, lat)]
        bylead = []
        for k in range(1, 7):
            values = [decomposition(blocks, y, x, k) for x in forecasts]
            n, full, n2, common = values[0]
            assert all(v[0] == n and v[2] == n2 for v in values)
            avg = {key: np.mean([v[1][key] for v in values], axis=0) for key in full}
            diagnostic = {
                key: np.mean([v[3][key] for v in values], axis=0) for key in common
            }
            bylead.append((n, avg))
            parts.append(stats(diagnostic).assign(model=tag, lead=k, **n2))
        loss = {f"h{k}": item["loss"] for k, (_, item) in enumerate(bylead, 1)}
        changes = stats(loss, list(loss) if tag == "continued" else None)
        for k, (counts, entry) in enumerate(bylead, 1):
            sub = changes[changes.name == f"h{k}"]
            results.append(
                sub.assign(
                    model=tag,
                    lead=k,
                    **counts,
                    hold=entry["hold"][0],
                    forecast=entry["forecast"][0],
                )
            )
        print("trajectory", tag, flush=True)
    return pd.concat(results, ignore_index=True), pd.concat(parts, ignore_index=True)


def run(sample, y, lat, folder):
    f, g = evaluate(sample, y, lat)
    table(folder / "persistence.csv", f)
    table(folder / "trajectory_attribution.csv", g)
