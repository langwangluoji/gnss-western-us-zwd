"""Predictions-only projection of a virtual vertical column.

The 100 m output is intentionally ignored when estimating the scale.
The archived neural network outputs are unchanged.
"""

import numpy as np
import pandas as pd

from domain import HERE, dump, digest, table
from resampling import stats
from vertical_score import ByStation, observations, predicted, LEVELS, METHODS
from layer_shape import LIMITS, R0

PLAN = HERE / "profile_projection_plan.json"
HEIGHTS = np.asarray(LEVELS, float)
assert LEVELS == (0, 100, 500, 1000)


def project(ground, first, second):
    """Globally minimise the two-height residual including pathological columns."""
    s = np.asarray([ground, first, second], dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("Missing column")
    g, b, c = s
    g = np.maximum(g, 0)
    # For g > 0 the derivative divided by 2g has a unique increasing
    # branch on r >= 0. On its decreasing branch the cost is concave.
    # A global minimum is an endpoint or the root on the increasing branch.
    a = g - 2 * c
    p = np.divide(-a, 6 * g, out=np.zeros_like(g), where=g > 0)
    lo = np.clip(np.sqrt(np.maximum(p, 0)), *LIMITS)
    hi = np.full_like(lo, LIMITS[1])
    for _ in range(54):
        mid = (lo + hi) * 0.5
        neg = (2 * g * mid**2 + a) * mid < b
        lo, hi = np.where(neg, mid, lo), np.where(neg, hi, mid)

    def dist(r):
        return (g * r - b) ** 2 + (g * r**2 - c) ** 2

    r = (lo + hi) / 2
    for endpoint in LIMITS:
        r = np.where(dist(endpoint) <= dist(r), endpoint, r)
    r = np.where(g == 0, R0, r)
    if np.any(dist(r) > dist(R0) + 1e-9):
        raise ArithmeticError("Fixed scale offers a smaller objective")
    return r


def column(values):
    """The only input is an array of forecasts, last axis in LEVELS order."""
    ground = np.maximum(values[..., 0], 0.0)
    r = project(values[..., 0], values[..., 2], values[..., 3])
    approximation = ground[..., None] * r[..., None] ** (HEIGHTS / 500)
    fixed = ground[..., None] * np.exp(-HEIGHTS / 2200)
    assert (approximation >= 0).all()
    assert (np.diff(approximation, axis=-1) <= 0).all()
    np.testing.assert_array_equal(approximation[..., 0], ground)
    return approximation, fixed, r


def verify_original(tag, method, period, source, h, metric, value):
    if method != "raw":
        return
    if period == "2019":
        if metric != "layer" or h != 500:
            return
        panel = pd.read_csv(HERE / "profile_estimators.csv", dtype={"name": str})
        row = panel[(panel.name == tag) & (panel.source == source)]
        ref = row.estimate.item()
    else:
        panel = pd.read_csv(HERE / "vertical_results.csv", dtype={"method": str})
        row = panel[
            (panel.period == period)
            & (panel.timing == "release")
            & (panel.source == source)
            & (panel.offset_m == h)
            & (panel.method == tag)
            & (panel.quality == "resolved")
        ]
        ref = row.macro.item() if metric == "layer" else row.upper_macro.item()
    np.testing.assert_allclose(value, ref, atol=5e-9, rtol=0)


def evaluate(raw, df, period, tag, source, h):
    mask = (df[f"gap{h}"] <= 500).to_numpy()
    if period == "2019":
        mask &= (df[f"localgap{h}"] <= 500).to_numpy()
    part = df.loc[mask]
    ground = part["integral" if source == "igra" else "local_ground"].to_numpy()
    layer = part[("igra" if source == "igra" else "left") + str(h)].to_numpy()
    upper = ground - layer
    assert np.isfinite(layer + ground).all()
    take = raw[:, mask]
    proj, fixed, r = column(take)
    d = LEVELS.index(h)
    sampler = ByStation(
        part.hour.to_numpy(), part.station.to_numpy(), int(period[:4])
    )
    meta = dict(
        period=period,
        tag=tag,
        source=source,
        offset_m=h,
        profiles=len(part),
        sites=part.station.nunique(),
        forecasts=r.size,
        ground_truncated=int((take[..., 0] < 0).sum()),
        zero_ground=int((take[..., 0] == 0).sum()),
        lower=int((r == LIMITS[0]).sum()),
        upper=int((r == LIMITS[1]).sum()),
        negative=int((take[..., d] < 0).sum()),
        increasing=int((take[..., d] > take[..., d - 1]).sum()),
        median_scale_km=float(np.median(-0.5 / np.log(r[take[..., 0] > 0]))),
    )
    scores = []
    for metric, obs in (("layer", layer), ("upper", upper)):
        out = {}
        for label, arr in (("raw", take), ("projection", proj), ("constant", fixed)):
            guess = arr[..., 0] - arr[..., d] if metric == "layer" else arr[..., d]
            out[label], _ = sampler.score(guess - obs)
            verify_original(tag, label, period, source, h, metric, out[label][0])
        for label in ("raw", "constant"):
            out["projection-" + label] = out["projection"] - out[label]
        scores.append(stats(out).assign(metric=metric, **meta))
    return pd.concat(scores, ignore_index=True)


def run():
    rows, diagnostics = [], []
    for period, timing in (("2019", "nominal"), ("2022-25", "release")):
        forecasts, data = predicted(observations(period, timing), period, METHODS)
        for tag in ("column_fixed", "column_adaptive"):
            x = forecasts[tag]
            y = column(x)[0]
            diff = float(np.max(np.abs(x - y)))
            assert diff < 0.002
            diagnostics.append(dict(tag=tag, period=period, maximum_mm=diff))
        for tag in ("111", "continued"):
            for source in ("igra", "interval") if period == "2019" else ("igra",):
                for h in LEVELS[1:]:
                    rows.append(evaluate(forecasts[tag], data, period, tag, source, h))
    results = pd.concat(rows, ignore_index=True)
    assert len(results) == 180 and results.valid_draws.eq(4096).all()
    table(HERE / "profile_projection_scores.csv", results)
    dump(
        HERE / "profile_projection_checks.json",
        dict(
            plan=digest(PLAN),
            columns=digest(HERE / "vertical_predictions.json"),
            layers=digest(HERE / "layer_sources.json"),
            code=digest(HERE / "profile_projection.py"),
            checks=diagnostics,
        ),
    )
    view = results[(results.name == "projection-raw") & (results.source == "igra")]
    cols = ["period", "tag", "offset_m", "metric", "estimate", "lo", "hi"]
    print(view[cols].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
