"""Exchange predicted column size and fraction without a measured input.

This is a retrospective attribution at the original western launch sites.
All scoring and resampling are on paired layout, member and launch indices.
"""

from itertools import product

import numpy as np
import pandas as pd

from domain import HERE, US, digest, dump, table
from resampling import stats
from vertical_score import ByStation, LEVELS, METHODS, observations, predicted

PLAN = HERE / "column_cross_plan.json"
PAIRS = {
    "strict": ("column_fixed", "column_adaptive"),
    "lift": ("110", "111"),
    "insert": ("full_raw", "111"),
    "enforce": ("111", "column_adaptive"),
    "extend": ("111", "continued"),
}
LEVEL = LEVELS.index(500)
CELLS = ("00", "10", "01", "11")
OLD = US / "20261224_sonde19" / "scores.csv"


def crossed(first, second):
    if first.ndim != 3 or first.shape != second.shape or first.shape[2] != len(LEVELS):
        raise ValueError("Unpaired surfaces and offsets")
    x = np.stack([first, second]).astype(float)
    g = x[..., 0]
    if not np.isfinite(x).all() or g.min() <= 1.0:
        raise ValueError("Fraction undefined or unstable")
    f = (g - x[..., LEVEL]) / g
    layer = {}
    upper = {}
    for i, j in product(range(2), repeat=2):
        k = f"{i}{j}"
        layer[k] = g[i] * f[j]
        upper[k] = g[i] * (1.0 - f[j])
        np.testing.assert_allclose(layer[k] + upper[k], g[i], rtol=0, atol=2e-12)
        if i == j:
            np.testing.assert_allclose(upper[k], x[i, ..., LEVEL], rtol=0, atol=2e-12)
    return layer, upper


def decomposition(cells):
    if set(cells) != set(CELLS):
        raise ValueError("Four crossed scores required")
    a, b, c, d = (cells[key] for key in CELLS)
    base = (b - a + d - c) / 2
    height = (c - a + d - b) / 2
    np.testing.assert_allclose(base + height, d - a, atol=2e-12, rtol=0)
    return dict(
        **cells, total=d - a, ground=base, fraction=height, interaction=d - b - c + a
    )


def score(sampler, estimates, truth):
    rows = {k: sampler.score(v - truth) for k, v in estimates.items()}
    values = decomposition({k: a[0] for k, a in rows.items()})
    sites = decomposition({k: a[1] for k, a in rows.items()})
    tab = stats(values)
    omit = []
    for key in tab.name:
        s = sites[key]
        np.testing.assert_allclose(values[key][0], s.mean(), atol=1e-10, rtol=0)
        jack = (s.sum() - s) / (len(s) - 1)
        omit.append((jack.min(), jack.max(), (s < 0).sum()))
    tab[["omit_min", "omit_max", "negative_sites"]] = np.asarray(omit)
    return tab


def summary(df, y, period, source):
    """Whole-column validation before asking for fine vertical resolution."""
    t = df["local_ground" if source == "local" else "integral"].to_numpy()
    assert np.isfinite(t).all()
    sampler = ByStation(df.hour.to_numpy(), df.station.to_numpy(), int(period[:4]))
    values = {}
    sites = {}
    for k, x in y.items():
        values[k], sites[k] = sampler.score(x[..., 0] - t)
    for k in METHODS:
        if k != "kriging":
            values[k + "-kriging"] = values[k] - values["kriging"]
    for a, b in PAIRS.values():
        values[b + "-" + a] = values[b] - values[a]
    if source == "igra":
        tab = pd.read_csv(HERE / "vertical_results.csv")
        when = "nominal" if period == "2019" else "release"
        block = tab.loc[
            tab.period.eq(period)
            & tab.timing.eq(when)
            & tab.quality.eq("all")
            & tab.source.eq("igra")
            & tab.offset_m.eq(500)
        ].set_index("method")
        assert block.cases.eq(len(df)).all()
        for k in METHODS:
            np.testing.assert_allclose(
                values[k][0], block.loc[k, "ground_macro"], rtol=0, atol=1e-9
            )
    result = stats(values).assign(
        period=period, source=source, n=len(df), sites=len(sampler.names)
    )
    result["legacy_macro"] = np.nan
    result["legacy_difference"] = np.nan
    if period == "2019":
        old = pd.read_csv(OLD, dtype={"h": str})
        label = "local_qc" if source == "local" else "igra"
        block = old[old["sample"].eq(label) & old.h.eq("0")].set_index("arm")
        for model, arm in (
            ("kriging", "kriging"),
            ("111", "joint"),
            ("continued", "control"),
        ):
            earlier = block.loc[arm]
            assert earlier.n == len(df)
            gap = values[model][0] - earlier.macro
            assert abs(gap) < 0.005
            result.loc[result.name.eq(model), ["legacy_macro", "legacy_difference"]] = [
                earlier.macro,
                gap,
            ]
    return result


def verify(values, period, timing, source, metric, a, b):
    if source == "interval":
        tab = pd.read_csv(HERE / "profile_estimators.csv")
        orig = tab[tab.source.eq("interval")].set_index("name").estimate
    else:
        tab = pd.read_csv(HERE / "vertical_results.csv")
        quality = "common" if period == "2019" else "resolved"
        old = tab.loc[
            tab.period.eq(period)
            & tab.timing.eq(timing)
            & tab.quality.eq(quality)
            & tab.source.eq("igra")
            & tab.offset_m.eq(500)
        ].set_index("method")
        orig = old.macro if metric == "layer" else old.upper_macro
    d = values.set_index("name").estimate
    np.testing.assert_allclose(d.loc[["00", "11"]], orig.loc[[a, b]], rtol=0, atol=1e-9)


def run():
    rows = []
    totals = []
    checks = []
    for period, when in (("2019", "nominal"), ("2022-25", "release")):
        forecasts, data = predicted(observations(period, when), period, METHODS)
        old = period == "2019"
        assert len(data) == (5481 if old else 39438)
        for source in ("igra", "local") if old else ("igra",):
            totals.append(summary(data, forecasts, period, source))
        valid = (data.gap500 <= 500).to_numpy()
        if old:
            valid &= (data.localgap500 <= 500).to_numpy()
        assert valid.sum() == (4190 if old else 33974)
        base = np.concatenate(
            [v[..., 0] for k, v in forecasts.items() if k != "kriging"]
        )
        assert base[:, valid].min() > 1
        x = forecasts["column_fixed"][:, valid]
        diff = np.max(np.abs(x[..., LEVEL] - x[..., 0] * np.exp(-500 / 2200)))
        assert diff < 0.002
        checks.append(
            dict(
                period=period,
                minimum_start_mm=float(base[:, valid].min()),
                fixed_max_discrepancy_mm=float(diff),
                profiles=int(valid.sum()),
            )
        )
        for threshold in (1, 20):
            take = valid & (base.min(0) >= threshold)
            df = data[take]
            sampler = ByStation(
                df.hour.to_numpy(), df.station.to_numpy(), int(period[:4])
            )
            for label, (a, b) in PAIRS.items():
                layer, upper = crossed(forecasts[a][:, take], forecasts[b][:, take])
                values = [
                    ("igra", "layer", df.igra500, layer),
                    ("igra", "upper", df.integral - df.igra500, upper),
                ]
                if old:
                    values.append(("interval", "layer", df.left500, layer))
                for source, metric, truth, products in values:
                    assert np.isfinite(truth).all()
                    result = score(sampler, products, truth.to_numpy())
                    if threshold == 1:
                        verify(result, period, when, source, metric, a, b)
                    rows.append(
                        result.assign(
                            period=period,
                            source=source,
                            metric=metric,
                            contrast=label,
                            first=a,
                            second=b,
                            minimum=threshold,
                            n=len(df),
                            sites=len(sampler.names),
                        )
                    )
    records = pd.concat(rows, ignore_index=True)
    ground = pd.concat(totals, ignore_index=True)
    assert len(records) == 400 and records.valid_draws.eq(4096).all()
    assert len(ground) == 54 and ground.valid_draws.eq(4096).all()
    table(HERE / "column_cross_scores.csv", records)
    table(HERE / "column_total_scores.csv", ground)
    inputs = [
        PLAN,
        HERE / "column_cross.py",
        HERE / "vertical_issue.py",
        HERE / "vertical_score.py",
        HERE / "vertical_predictions.json",
        HERE / "profile_estimators.csv",
        HERE / "layer_sources.json",
        OLD,
    ]
    dump(
        HERE / "column_cross_checks.json",
        dict(inputs={p.name: digest(p) for p in inputs}, checks=checks),
    )
    focus = records.loc[records.metric.eq("layer") & records.minimum.eq(1)]
    assert len(focus) == 120
    print(
        focus.pivot(
            index=["period", "source", "contrast"], columns="name", values="estimate"
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
