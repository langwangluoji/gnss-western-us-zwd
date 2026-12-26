"""Post hoc benchmark on matched 2022–25 IGRA releases, without refitting.

From the repository root run sounding_surface.py once, followed by this module.
Only aggregate scores, counts and hashes leave the local cache.
"""

import numpy as np
import pandas as pd

import gpt3_baseline as gpt
from sounding_surface import BASE, FIELD, PERIOD, SURFACE, cohort, digest, saas_mm
from domain import dump, table
from profile_support import combine, site_matrix
from resampling import DRAWS, multiplicities, stats
from vertical_score import ByStation

ROOT = "111"
PANEL = (ROOT, "kriging", "gpt3", "saas_gpt3", "saas_surface", "saas_surface_datum")


def release_mjd(release):
    return (release - pd.Timestamp("1858-11-17")).dt.total_seconds().to_numpy() / 86400


def inputs():
    launches, predictions = cohort()
    surface = pd.read_csv(SURFACE, parse_dates=["nominal"])
    data = launches.merge(surface, on=["station", "nominal"], validate="one_to_one")
    pd.testing.assert_frame_equal(data[launches.columns], launches)
    np.testing.assert_allclose(data.adj_mm, data.height_corr, atol=1e-9, rtol=0)
    if data.replay_mm.abs().max() >= 1e-7:
        raise ValueError("Replayed profile differs")
    g = gpt.predict(gpt.DEFAULT_GRID, data.lat, data.lon, data.height, release_mjd(data.release))
    np.testing.assert_allclose(
        g["saas_mm"], saas_mm(t_k=g["t_k"], e_hpa=g["e_hpa"]), rtol=0, atol=1e-9
    )
    # Only the last two variants see temperature and humidity at the verification site.
    measured = gpt.saastamoinen_mm(e_hpa=data.e_hpa.to_numpy(), t_k=data.t_k.to_numpy())
    np.testing.assert_allclose(
        measured, saas_mm(t_k=data.t_k, e_hpa=data.e_hpa), rtol=0, atol=1e-9
    )
    predictions.update(
        gpt3=g["gpt3_mm"][None],
        saas_gpt3=g["saas_mm"][None],
        saas_surface=measured[None],
        saas_surface_datum=(measured + data.adj_mm.to_numpy())[None],
    )
    errors = {k: predictions[k] - data.integral.to_numpy() for k in PANEL}
    if not all(np.isfinite(v).all() for v in errors.values()):
        raise ValueError("Missing paired prediction")
    return data, errors


def station_metrics(site, error):
    """Average metric across each member first. No ensemble averaging of predictions."""
    se = pd.DataFrame(error.T).groupby(site).mean()
    ae = pd.DataFrame(abs(error.T)).groupby(site).mean()
    mse = pd.DataFrame(error.T**2).groupby(site).mean()
    return pd.DataFrame(dict(
        macro_rmse_mm=np.sqrt(mse).mean(axis=1),
        macro_mae_mm=ae.mean(axis=1),
        macro_bias_mm=se.mean(axis=1),
    ))


def score(data, errors, mask, label, minimum):
    # Match profile_support.py exactly, including the original random draws.
    site = data.station.to_numpy()[mask]
    engine = ByStation(data.hour.to_numpy()[mask], site, 2022)
    count = engine.count.sum(0)
    keep = count >= minimum
    size = int(keep.sum())
    if size < 2:
        raise ValueError("Insufficient sounding sites")
    weights = multiplicities(size, DRAWS, np.random.default_rng(20261226 + size))
    result, rows = {}, []
    launch = np.isin(site, engine.names[keep])
    common = dict(sample=label, minimum=minimum, sites=size, launches=int(launch.sum()))
    comparisons = {}
    for name in PANEL:
        e = errors[name][:, mask]
        a = site_matrix(engine, e)[:, keep]
        result[name] = combine(a, weights)
        sc = station_metrics(site, e).loc[engine.names[keep]]
        np.testing.assert_allclose(a[0], sc.macro_rmse_mm.to_numpy(), atol=1e-9, rtol=0)
        pooled = np.sqrt(np.mean(e[:, launch] ** 2, axis=1)).mean()
        rows.append(dict(**common, name=name, **sc.mean().to_dict(), pooled_rmse_mm=pooled))
        if name != ROOT:
            comparisons[f"{ROOT}-{name}"] = result[ROOT] - result[name]
    # Compare the two wet terms under identical GPT3 thermodynamic inputs.
    comparisons["saas_gpt3-gpt3"] = result["saas_gpt3"] - result["gpt3"]
    interval = stats({**result, **comparisons}).assign(**common)
    return rows, interval


def verify(intervals):
    original = pd.read_csv(FIELD / "profile_support.csv")
    original = original.loc[
        original.period.eq(PERIOD) & original.metric.eq("ground")
        & original.sampling.eq("time_site")
        & original.name.isin([ROOT, "kriging", "111-kriging"])
    ]
    audit = intervals[intervals["sample"].eq("all")].merge(
        original, on=["name", "minimum"], suffixes=("", "_old"), validate="one_to_one"
    )
    if len(audit) != 12:
        raise ValueError("Original score roster")
    for key in ("estimate", "lo", "hi", "sites", "valid_draws"):
        np.testing.assert_allclose(audit[key], audit[key + "_old"], atol=2e-9, rtol=0)
    np.testing.assert_array_equal(audit.launches, audit.n)


def run():
    data, errors = inputs()
    offset = (data.surface_z - data.H).abs()
    strict = (data.fallback.eq(0) & (offset <= 1.0)).to_numpy()
    settings = [("all", np.ones(len(data), dtype=bool), n) for n in [1, 30, 120, 365]]
    settings.extend(("reported_1m", strict, n) for n in [1, 120])
    rows, intervals = [], []
    for sample, mask, minimum in settings:
        summary, ci = score(data, errors, mask, sample, minimum)
        rows.extend(summary)
        intervals.append(ci)
    tab = pd.DataFrame(rows)
    ci = pd.concat(intervals, ignore_index=True)
    verify(ci)
    stations = data.station.to_numpy()
    per_site = pd.DataFrame({
        k: station_metrics(stations, errors[k]).macro_rmse_mm for k in PANEL
    })
    per_site.insert(0, "launches", data.groupby("station").size())
    per_site.index.name = "station"
    np.testing.assert_allclose(
        per_site[list(PANEL)].mean().values, tab.loc[:len(PANEL)-1, "macro_rmse_mm"],
        atol=1e-9, rtol=0,
    )
    table(BASE / "sounding_site_rmse.csv", per_site.reset_index())
    table(BASE / "sounding_metrics.csv", tab)
    table(BASE / "sounding_intervals.csv", ci)
    dump(BASE / "sounding_checks.json", dict(
        post_hoc=True, launches=len(data), sites=int(data.station.nunique()),
        start_utc=str(data.release.min()), end_utc=str(data.release.max()),
        draws=DRAWS, bootstrap="paired time (14-day blocks) and launch sites, pointwise 95%",
        height_substitutions=int(data.fallback.sum()), max_height_offset_m=float(offset.max()),
        max_abs_height_adjustment_mm=float(data.adj_mm.abs().max()),
        max_profile_replay_error_mm=float(data.replay_mm.abs().max()),
        humidity={k: int(v) for k, v in data.humidity.value_counts().items()},
        same_profile_surface=True, grid_sha256=gpt.GRID_SHA256,
        surface_sha256=digest(SURFACE),
        prior_sha256={n: digest(FIELD / n) for n in [
            "vertical_predictions.json", "layer_sources.json", "profile_support.csv",
            "profile_support.py", "vertical_score.py", "resampling.py"
        ]},
        reproduced_original_rows=12,
    ))
    print(tab.round(4).to_string(index=False))
    print(ci[(ci["sample"] == "all") & (ci.minimum == 1)].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
