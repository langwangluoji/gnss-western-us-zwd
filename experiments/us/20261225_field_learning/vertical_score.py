"""Match integrated path drops and upper columns at the same place and time."""

import argparse
import numpy as np
import pandas as pd

from domain import HERE, STORE, digest, read, table, utc, dump
from vertical_issue import HOME, LAYOUTS, LEVELS, TAGS, SEEDS
from resampling import stats, ratio, DRAWS, multiplicities

METHODS = ("kriging",) + TAGS


def observations(name, when):
    path = STORE / f"vertical/layers_{name}.csv"
    expected = read(HERE / "layer_sources.json")["periods"][name]
    assert digest(path) == expected["file"]
    if name == "2019":
        df = pd.read_csv(path)
        assert len(df) == 5481
    else:
        df = pd.read_csv(path, parse_dates=["release", "nominal"])
        df = df[
            df[when].dt.year.between(2022, 2025)
            & df[when].dt.hour.isin((0, 11, 12, 23))
        ].copy()
        df["hour"] = df[when].values.astype("datetime64[h]").astype(np.int64)
    assert not df.duplicated(["hour", "station"]).any()
    return df.sort_values(["hour", "station"]).reset_index(drop=True)


def predicted(df, name, models):
    results = {}
    layouts = LAYOUTS if name == "2019" else ["ngl"]
    for model in models:
        values = []
        for seed in [0] if model == "kriging" else SEEDS:
            for layout in layouts:
                path = HOME / f"{layout}_{model}_{seed}.npz"
                info = read(path.with_suffix(".json"))
                assert info["data"] == digest(path) and info["code"] == digest(
                    HERE / "vertical_issue.py"
                )
                assert tuple(info["levels"]) == LEVELS
                with np.load(path) as f:
                    t = np.searchsorted(f["ts"], df.hour.values)
                    site = pd.Index(f["sites"]).get_indexer(df.station)
                    np.testing.assert_array_equal(f["ts"][t], df.hour)
                    assert site.min() >= 0
                    a = f["p"][t, site]
                    values.append(a)
        results[model] = np.stack(values).astype(float)
    common = np.logical_and.reduce(
        [np.isfinite(v).all((0, 2)) for v in results.values()]
    )
    return {k: v[:, common] for k, v in results.items()}, df.loc[common].reset_index(
        drop=True
    )


class ByStation:
    def __init__(self, ts, sites, year, draws=DRAWS):
        self.names, self.site = np.unique(sites, return_inverse=True)
        self.site = self.site.ravel()
        n = len(self.names)
        b = (ts - utc(f"{year}-01-01")) // (14 * 24)
        assert b.min() >= 0
        k = int(b.max() + 1)
        self.id = b * n + self.site
        self.weights = multiplicities(k, draws, np.random.default_rng(11924 + year))
        self.shape = (k, n)
        self.count = self.sum(np.ones_like(b))

    def sum(self, values):
        return np.bincount(
            self.id, weights=values, minlength=np.prod(self.shape)
        ).reshape(self.shape)

    def score(self, error):
        ss = np.stack([self.sum(e**2) for e in error])
        nfit = len(error)
        k, n = self.shape
        mass = self.weights @ ss.transpose(1, 0, 2).reshape(k, nfit * n)
        count = self.weights @ self.count
        result = np.sqrt(
            ratio(mass.reshape(len(self.weights), nfit, n), count[:, None, :])
        )
        stat = np.nanmean(result, axis=(1, 2))
        site = result[0].mean(0)
        assert np.isfinite(site).all()
        return stat, site


def analyze(name, when, source, df, forecasts, quality, d, draws):
    j = LEVELS.index(d)
    valid = df[f"{source}{d}"].notna().values
    if quality == "resolved":
        valid &= (
            df[f"{'localgap' if source == 'local' else 'gap'}{d}"].to_numpy() <= 500
        )
    if quality == "common":
        valid &= (df[f"localgap{d}"] <= 500).values & (df[f"gap{d}"] <= 500).values
    if quality == "reported":
        valid &= (df[f"gap{d}"] <= 500).values & (df["fallback"] == 0).values
    data = df[valid]
    a = data[f"{source}{d}"].values
    base = data["integral" if source == "igra" else "local_ground"].values
    obs = base - a
    meta = dict(
        period=name,
        timing=when,
        source=source,
        quality=quality,
        offset_m=d,
        cases=len(data),
        sites=data.station.nunique(),
    )
    engine = ByStation(data.hour.values, data.station.values, int(name[:4]), draws)
    performances = {}
    upper = {}
    rows = []
    stations = []
    pairs = []
    for tag, all_estimates in forecasts.items():
        v = all_estimates[:, valid]
        ground = v[:, :, 0]
        for kind in ("internal", "fixed_from_ground"):
            label = tag if kind == "internal" else tag + "_post"
            elevated = v[:, :, j] if kind == "internal" else ground * np.exp(-d / 2200)
            drop = ground - elevated
            err = drop - a
            macro, site = engine.score(err)
            above, upper_site = engine.score(elevated - obs)
            performances[label] = macro
            upper[label] = above
            pooled = np.mean(np.sqrt(np.mean(err**2, axis=1)))
            ground_macro = engine.score(ground - base)[0][0]
            rows.append(
                dict(
                    **meta,
                    method=label,
                    macro=macro[0],
                    mean_drop_mm=drop.mean(),
                    observed_drop_mm=a.mean(),
                    upper_macro=above[0] if source == "igra" else np.nan,
                    ground_macro=ground_macro,
                    pooled=pooled,
                    bias=err.mean(),
                    mae=np.abs(err).mean(),
                    nonpositive_fraction=(drop <= 0).mean(),
                    station_worst=site.max(),
                    station_best=site.min(),
                    median_drop_fraction=np.median(
                        drop[ground > 0] / ground[ground > 0]
                    ),
                    nonpositive_ground=(ground <= 0).mean(),
                    valid_block_draws=int(np.isfinite(macro[1:]).sum()),
                )
            )
            if (
                (when == "release" or name == "2019")
                and quality == "resolved"
                and d == 500
            ):
                for loc, sm, top in zip(engine.names, site, upper_site):
                    use = data.station.values == loc
                    stations.append(
                        dict(
                            **meta,
                            method=label,
                            station=loc,
                            n=int(use.sum()),
                            layer_rmse=sm,
                            upper_rmse=top if source == "igra" else np.nan,
                            observed_drop_mm=a[use].mean(),
                            mean_drop_mm=drop[:, use].mean(),
                            nonpositive_fraction=(drop[:, use] <= 0).mean(),
                        )
                    )
        pairs.append((tag, tag + "_post"))
    pairs.extend(
        [
            ("111", "110"),
            ("111", "full_raw"),
            ("110", "full_raw"),
            ("continued", "111"),
            ("111", "kriging"),
            ("column_adaptive", "111"),
            ("column_fixed", "111"),
            ("column_adaptive", "column_fixed"),
            ("column_adaptive", "continued"),
        ]
    )
    ci = []
    for what, values in (("layer", performances), ("upper", upper)):
        if source != "igra" and what == "upper":
            continue
        effects = {
            f"{p}-{q}": values[p] - values[q]
            for p, q in pairs
            if p in values and q in values
        }
        ci.append(stats(effects).assign(**meta, metric=what))
    return rows, stations, ci


def run(smoke):
    tags = ("kriging", "continued") if smoke else METHODS
    records = []
    by_station = []
    contrasts = []
    for name, when in (
        ("2019", "nominal"),
        ("2022-25", "release"),
        ("2022-25", "nominal"),
    ):
        observed = observations(name, when)
        models, data = predicted(observed, name, tags)
        print(name, when, len(observed), "eligible", len(data), flush=True)
        for source in ("local", "igra") if name == "2019" else ("igra",):
            options = ["resolved", "all"]
            if name == "2019":
                options.append("common")
            if source == "igra":
                options.append("reported")
            for quality in options:
                for d in (
                    (500,) if smoke or quality in ("common", "reported") else LEVELS[1:]
                ):
                    rows, stations, paired = analyze(
                        name,
                        when,
                        source,
                        data,
                        models,
                        quality,
                        d,
                        128 if smoke else DRAWS,
                    )
                    records.extend(rows)
                    by_station.extend(stations)
                    contrasts.extend(paired)
    summary = pd.DataFrame(records)
    ci = pd.concat(contrasts, ignore_index=True)
    focus = summary[(summary.offset_m == 500) & (summary.quality == "resolved")]
    print(
        focus[
            [
                "period",
                "timing",
                "source",
                "method",
                "cases",
                "macro",
                "upper_macro",
                "mean_drop_mm",
                "nonpositive_fraction",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if not smoke:
        table(HERE / "vertical_results.csv", summary)
        table(HERE / "vertical_stations.csv", pd.DataFrame(by_station))
        table(HERE / "vertical_changes.csv", ci)
        archive = [read(p) for p in sorted(HOME.glob("*.json"))]
        assert len(archive) == (len(LAYOUTS) + 1) * (len(TAGS) * 2 + 1)
        dump(HERE / "vertical_predictions.json", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
