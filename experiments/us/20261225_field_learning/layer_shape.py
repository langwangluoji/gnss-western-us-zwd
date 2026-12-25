"""Evaluate vertical ratios after fixing the total only in the score.

No measured value is passed to a neural model. Each column of predictions is
read from the original immutable files. Oracle curves are score bounds.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from domain import HERE, digest, dump, table, utc
from vertical_score import observations, predicted, METHODS, LEVELS
from resampling import DRAWS, multiplicities, stats

PLAN = HERE / "layer_shape_plan.json"
IDX = [LEVELS.index(d) for d in (0, 500, 1000)]
LIMITS = (np.exp(-0.5), np.exp(-0.5 / 4))
R0 = np.exp(-0.5 / 2.2)


def solve(fractions):
    """Best 500 m survival ratio at a known total, including the endpoints."""
    f = np.asarray(fractions, float)
    if f.ndim != 2 or f.shape[1] != 2 or not np.isfinite(f).all():
        raise ValueError("Require finite remaining fractions at two heights")
    b, c = f.T
    if np.any((b < 0) | (b > 1) | (c < 0) | (c > b)):
        raise ValueError("Invalid remaining column")
    lo = np.zeros_like(b)
    hi = np.ones_like(b)
    for _ in range(55):
        r = (lo + hi) / 2
        # Half the derivative of (b-r)^2 + (c-r^2)^2.
        below = 2 * r**3 + (1 - 2 * c) * r - b < 0
        lo, hi = np.where(below, r, lo), np.where(below, hi, r)
    return np.where(b == 0, 0.0, np.where(c == 1, 1.0, (lo + hi) / 2))


def curve(r):
    return np.stack([r, np.square(r)], axis=-1)


def departure(frac):
    return np.square(frac[..., 0]) - frac[..., 1]


def verify(f, r, count=36):
    error = 0.0
    # Compare objective values to avoid instability of the argmin at the boundary.
    for i in np.linspace(0, len(f) - 1, min(count, len(f)), dtype=int):

        def loss(x):
            return (f[i, 0] - x) ** 2 + (f[i, 1] - x * x) ** 2

        for pair in [(0, 1), LIMITS]:
            check = minimize_scalar(
                loss, bounds=pair, method="bounded", options={"xatol": 1.0e-14}
            )
            assert check.success
            minimum = min(check.fun, *(loss(t) for t in pair))
            error = max(error, abs(minimum - loss(np.clip(r[i], *pair))))
    assert error < 5e-13
    return float(error)


class Average:
    """Profile weights, with whole 14-day blocks resampled within the period."""

    def __init__(self, clock, period, draws=DRAWS):
        year = int(period[:4])
        self.i = (np.asarray(clock) - utc(f"{year}-01-01")) // (14 * 24)
        assert self.i.min() >= 0
        self.k = int(self.i.max() + 1)
        self.mult = multiplicities(self.k, draws, np.random.default_rng(11924 + year))
        self.den = self.mult @ np.bincount(self.i, minlength=self.k)
        assert self.den.min() > 0

    def means(self, x):
        x = np.asarray(x)
        assert x.ndim == 2 and x.shape[1] == len(self.i)
        sums = np.stack([np.bincount(self.i, v, self.k) for v in x], axis=1)
        return (self.mult @ sums) / self.den[:, None]


def within(key, ref, est):
    """Centre estimates and measured departures on identical groups."""
    _, ids = np.unique(key, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    size = np.bincount(ids)
    valid = (size[ids] > 1) & np.isin(key[:, -1], [0, 12])

    def demean(v):
        return (v - (np.bincount(ids, v) / size)[ids])[valid]

    obs = demean(ref)
    sim = np.stack([demean(v) for v in est])
    loss = ((obs - sim) ** 2).mean(-1)
    cov = (sim * obs).mean(-1)
    obsvar = (obs**2).mean()
    predvar = (sim**2).mean(-1)
    np.testing.assert_allclose(loss, obsvar + predvar - 2 * cov, atol=1e-10)
    return dict(
        centred_n=int(valid.sum()),
        groups=len(np.unique(ids[valid])),
        measured_rms_mm=np.sqrt(obsvar),
        predicted_rms_mm=np.sqrt(predvar).mean(),
        cross_moment_mm2=cov.mean(),
        difference_rms_mm=np.sqrt(loss).mean(),
        reduction_mm2=(obsvar - loss).mean(),
    )


def shape_score(total, measured, estimates, groups, block):
    """Return all metrics on the exact same profile support."""
    optimal = solve(measured)
    full = np.broadcast_to(R0, len(measured))
    candidates = {
        "scale_2.2": curve(full)[None],
        "best_exponential": curve(optimal)[None],
        "best_1_to_4": curve(np.clip(optimal, *LIMITS))[None],
        **estimates,
    }
    assert np.isfinite(total).all() and np.all(total > 0)
    truth = total * departure(measured)
    profiles = {}
    output = []
    values = {}
    metrics = {}
    audit = dict(
        loss_difference=verify(measured, optimal),
        exponential_residual_mm=0.0,
        rmse_decomposition_error_mm2=0.0,
    )
    for name, frac in candidates.items():
        assert frac.ndim == 3 and frac.shape[1:] == measured.shape
        err = (frac - measured) * total[None, :, None]
        loss = np.square(err).mean(-1)
        b = total * departure(frac)
        e = b - truth
        if name.startswith(("best_", "scale_", "column_")):
            # Tests also cover previously archived single-precision predictions.
            residual = float(np.abs(b).max())
            audit["exponential_residual_mm"] = max(
                audit["exponential_residual_mm"], residual
            )
            assert residual < 0.002, (name, residual)
        profiles[name] = loss
        rmse = np.sqrt(block.means(loss)).mean(axis=1)
        misfit = np.sqrt(block.means(e**2)).mean(axis=1)
        reduction = block.means(2 * b * truth - b**2)
        identity = block.means(e**2) + reduction - block.means(truth[None] ** 2)
        audit["rmse_decomposition_error_mm2"] = max(
            audit["rmse_decomposition_error_mm2"], float(np.max(np.abs(identity)))
        )
        assert np.max(np.abs(identity)) < 1.0e-9
        metrics[name] = dict(
            ratios_rmse_mm=rmse,
            departure_rmse_mm=misfit,
            departure_bias_mm=block.means(e).mean(axis=1),
            departure_gain_mm2=reduction.mean(axis=1),
        )
        values.update({name + ":" + k: v for k, v in metrics[name].items()})
        output.append(dict(model=name, **within(groups, truth, b)))
    assert np.all(profiles["best_1_to_4"] >= profiles["best_exponential"] - 1e-9)
    assert np.all(profiles["scale_2.2"] >= profiles["best_1_to_4"] - 1e-9)
    for key in ("column_fixed", "column_adaptive"):
        if key in profiles:
            assert np.all(
                np.sqrt(profiles[key]) >= np.sqrt(profiles["best_1_to_4"]) - 0.002
            )
    for first, second in [
        ("111", "110"),
        ("111", "full_raw"),
        ("column_adaptive", "column_fixed"),
        ("continued", "column_adaptive"),
        ("continued", "111"),
        ("continued", "scale_2.2"),
    ]:
        if first in metrics and second in metrics:
            for k in ("ratios_rmse_mm", "departure_rmse_mm"):
                values[f"{first}-{second}:{k}"] = metrics[first][k] - metrics[second][k]
    return stats(values), pd.DataFrame(output), audit


def evaluate(df, estimates, period, source, threshold, gap, draws=DRAWS):
    meta = dict(period=period, source=source, threshold_mm=threshold, max_gap_m=gap)
    valid = (df.gap1000 <= gap).to_numpy()
    if source == "igra":
        columns = df.integral.to_numpy()
        layers = df[["igra500", "igra1000"]].to_numpy()
    elif source == "local":
        assert period == "2019"
        valid &= (df.localgap1000 <= gap).to_numpy()
        columns = df.local_ground.to_numpy()
        layers = df[["left500", "left1000"]].to_numpy()
    else:
        raise ValueError(source)
    meta["available"] = len(df)
    meta["resolved"] = int(valid.sum())
    valid &= columns >= threshold
    meta["observed_threshold"] = int(valid.sum())
    for pred in estimates.values():
        valid &= np.all(pred[:, :, IDX[0]] >= threshold, axis=0)
    total = columns[valid]
    measured = 1 - layers[valid] / total[:, None]
    forecasts = {}
    for name, pred in estimates.items():
        p = pred[:, valid][:, :, IDX].astype(float)
        forecasts[name] = p[:, :, 1:] / p[:, :, 0:1]
    subset = df.loc[valid]
    ts = pd.to_datetime(subset.nominal)
    site = pd.factorize(subset.station)[0]
    key = np.column_stack([site, ts.dt.month, ts.dt.hour])
    # Retain off-cycle records for uncentred results. Within-group analysis
    # only uses repeated nominal launches at 00 and 12 UTC.
    block = Average(subset.hour, period, draws)
    scores, centred, audit = shape_score(total, measured, forecasts, key, block)
    meta.update(
        n=len(total),
        sites=subset.station.nunique(),
        elevated=int((layers[valid, 1] > 2 * layers[valid, 0]).sum()),
        median_abs_departure_mm=np.median(np.abs(total * departure(measured))),
    )
    print(meta, flush=True)
    return scores.assign(**meta), centred.assign(**meta), {**meta, **audit}


def run():
    records = []
    for period, timing in [("2019", "nominal"), ("2022-25", "release")]:
        inputs = observations(period, timing)
        estimates, frame = predicted(inputs, period, METHODS)
        for source in ("igra", "local") if period == "2019" else ("igra",):
            for threshold, gap in ((20, 500), (10, 500), (40, 500), (20, 250)):
                records.append(
                    evaluate(frame, estimates, period, source, threshold, gap)
                )
    for i, suffix in enumerate(("metrics", "centred")):
        table(HERE / f"layer_shape_{suffix}.csv", pd.concat([v[i] for v in records]))
    dump(
        HERE / "layer_shape_checks.json",
        dict(
            plan=digest(PLAN),
            code=digest(HERE / "layer_shape.py"),
            forecasts=digest(HERE / "vertical_predictions.json"),
            panels=[v[2] for v in records],
        ),
    )


if __name__ == "__main__":
    run()
