"""Sensitivity to the vertical meaning of the user-supplied 2019 table.

Use only exposed western balloons and immutable predictions. Retain the
endpoint calculation even if another rule gives closer agreement. The
stored column differences provide a separate processing check.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from domain import HERE, STORE, H, digest, read, table, dump
from vertical_score import observations, predicted, METHODS, ByStation
from resampling import stats
from layers import LOCAL, OLD, checked, archive, masks2019, OFFSETS, layer_data

DEST = STORE / "vertical/reading.csv"
PLAN = HERE / "profile_reading_plan.json"


def units(t, e):
    return 1.0e-3 * e * (22.1 + 373900.0 / t) / t


def partial(z, t, e, height, start, cut):
    """Accumulate complete intervals and a partial last one using row means."""
    u = units(t, e)
    z0 = height + cut
    if not z[start] <= z0 <= z[-1]:
        raise ValueError("Height beyond supplied profile")
    if (np.diff(z[start:]) < 0.0).any() or z[0] != height or start not in (0, 1):
        raise ValueError("Check layer order or datum")
    # Keep the signed launch correction of the original experiment.
    result = 0.5 * (u[0] + u[start]) * (z[start] - height)
    for i in range(start, len(z) - 1):
        if z[i] >= z0:
            break
        result += (min(z[i + 1], z0) - z[i]) * u[i]
    return result


def storage(z, column, start, cut):
    """Observed column drop to the requested height, with linear interpolation."""
    v = z[0] + cut
    base = z[start:]
    if not base[0] <= v <= base[-1] or np.min(np.diff(base)) < 0:
        raise ValueError("Invalid brackets")
    i = max(start, np.searchsorted(base, v, side="left") + start - 1)
    if z[i + 1] <= z[i]:
        raise ValueError("Duplicate bracket")
    f = (v - z[i]) / (z[i + 1] - z[i])
    delta = (column[0] - column[i]) + f * (column[i] - column[i + 1])
    return delta


def semantics(x, p, t, e):
    """Both consecutive endpoint pressures must match within 0.02 hPa."""
    ranks = np.argmin(np.abs(x[:, 2, None] - p[None]), axis=-1)
    ok = np.abs(p[ranks] - x[:, 2]) <= 0.0200001
    keep = ok[:-1] & ok[1:] & (np.diff(ranks) == 1) & (np.diff(x[:, 0]) > 0)
    lo = ranks[:-1][keep]

    def errors(key, u):
        m = x[:-1, key][keep]
        a, b = u[lo], u[lo + 1]
        return np.column_stack((m - a, m - (a + b) / 2, m - b))

    return np.column_stack((errors(1, t), errors(3, e)))


def reconstruct():
    sites, selected = masks2019()
    observed = observations("2019", "nominal")
    observed["nominal"] = pd.to_datetime(observed.nominal)
    observed = observed.set_index(["station", "nominal"], verify_integrity=True)
    assert len(selected) == len(observed) == 5481
    rows, checks = [], []
    for s in sites.itertuples():
        st = s.site
        f = checked(Path.cwd() / "data/data/2019" / f"{st}_met")
        r = checked(LOCAL / "noaa" / f"{st}.txt")
        local = pd.read_csv(f, usecols=[0, 5, 6, 7, 8, 9], parse_dates=[0])
        by_hour = {
            stamp: d[["ELV", "TS", "PS", "WPS", "ZWD"]].to_numpy(float)
            for stamp, d in local.groupby(local.columns[0], sort=False)
        }
        targets = observed.loc[st]
        inputs = []
        for stamp, _, a in archive.parse(r):
            if stamp not in targets.index:
                continue
            row = targets.loc[stamp]
            if row.qc_local != "pass":
                continue
            first = 0 if row.first_used else 1
            x = by_hour[stamp]
            z, temp, _, vapor, stored = x.T
            assert np.isfinite(x).all() and abs(stored[0] - row.local_ground) < 1e-8
            p, t, e, _ = layer_data(a, s.lat)
            inputs.append(semantics(x[first:], p, t, e))
            out = dict(station=st, hour=row.hour)
            for cut in OFFSETS:
                v = partial(z, temp, vapor, s.H, first, cut)
                np.testing.assert_allclose(v, row["left" + str(cut)], rtol=0, atol=1e-8)
                out[f"interval{cut}"] = v
                out[f"stored{cut}"] = storage(z, stored, first, cut)
            rows.append(out)
        mismatch = np.vstack(inputs)
        checks.append((st, mismatch))
    data = pd.DataFrame(rows).sort_values(["hour", "station"])
    assert len(data) == 5479 and not data.duplicated(["station", "hour"]).any()
    table(DEST, data)
    checks.insert(0, ("all", np.vstack([x for _, x in checks])))
    metrics = []
    for station, err in checks:
        for n, label in enumerate(("temperature_K", "vapour_hPa")):
            v = np.abs(err[:, n * 3 : n * 3 + 3])
            metrics.append(
                dict(
                    station=station,
                    measurement=label,
                    n=len(v),
                    lower=np.median(v[:, 0]),
                    mid=np.median(v[:, 1]),
                    upper=np.median(v[:, 2]),
                    closer=np.mean(v[:, 1] < np.minimum(v[:, 0], v[:, 2])),
                    p95_mid=np.quantile(v[:, 1], 0.95),
                )
            )
    results = pd.DataFrame(metrics)
    print(results.head(2).to_string(index=False))
    table(HERE / "profile_intervals.csv", results)
    dump(
        HERE / "profile_rows.json",
        dict(
            sha256=digest(DEST),
            count=len(data),
            plan=digest(PLAN),
            original=digest(OLD / "provenance.json"),
            layers=digest(HERE / "layer_sources.json"),
            reintegrate=digest(H / "audit/reintegrate.py"),
            program=digest(__file__),
        ),
    )


def series():
    info = read(HERE / "profile_rows.json")
    assert info["sha256"] == digest(DEST) and info["plan"] == digest(PLAN)
    assert info["layers"] == digest(HERE / "layer_sources.json")
    assert info["original"] == digest(OLD / "provenance.json")
    assert info["reintegrate"] == digest(H / "audit/reintegrate.py")
    assert info["program"] == digest(__file__)
    df = observations("2019", "nominal")
    reading = pd.read_csv(DEST)
    data = df.merge(reading, on=["station", "hour"], how="left", validate="1:1")
    assert len(data) == len(df)
    return data


def methods(d, h):
    return {
        tag: d[key + str(h)].to_numpy(float)
        for tag, key in zip(
            ("endpoint", "interval", "stored", "igra"),
            ("local", "interval", "stored", "igra"),
        )
    }


def mask(d, h, resolved):
    keep = d[f"local{h}"].notna()
    if resolved:
        keep &= (d[f"localgap{h}"] <= 500) & (d[f"gap{h}"] <= 500)
    return keep.to_numpy()


def pooled(draw, error):
    def average(x):
        return (draw.weights @ draw.sum(x).sum(1)) / (draw.weights @ draw.count.sum(1))

    mean = average(error)
    square = average(error**2)
    return dict(
        rmse=np.sqrt(square),
        bias=mean,
        mae=average(np.abs(error)),
        mse=square,
        squared_bias=mean**2,
        centred=square - mean**2,
    )


def reading_errors(frame):
    records = []
    for cut in OFFSETS:
        for resolved in (False, True):
            data = frame[mask(frame, cut, resolved)]
            d = methods(data, cut)
            assert all(np.isfinite(v).all() for v in d.values())
            sampler = ByStation(data.hour.values, data.station.values, 2019)
            for ref in ("igra", "stored"):
                errors = {
                    k: pooled(sampler, v - d[ref]) for k, v in d.items() if k != ref
                }
                errors["interval-endpoint"] = {
                    k: errors["interval"][k] - errors["endpoint"][k]
                    for k in errors["endpoint"]
                }
                for key, measures in errors.items():
                    np.testing.assert_allclose(
                        measures["squared_bias"] + measures["centred"],
                        measures["mse"],
                        rtol=0,
                        atol=1.0e-10,
                    )
                    records.append(
                        stats(measures).assign(
                            reference=ref,
                            method=key,
                            h=cut,
                            resolved=resolved,
                            n=len(data),
                            sites=data.station.nunique(),
                        )
                    )
    table_out = pd.concat(records, ignore_index=True)
    print(
        table_out.query(
            "reference=='igra' and h==500 and resolved and name in ('bias','rmse')"
        )[["method", "name", "estimate", "lo", "hi", "n"]].to_string(index=False)
    )
    return table_out


def compare(frame, smoke=False):
    subset = ("continued", "kriging") if smoke else METHODS
    forecasts, data = predicted(frame, "2019", subset)
    use = mask(data, 500, True)
    d = data[use]
    assert len(d) == 4190
    sampler = ByStation(d.hour.values, d.station.values, 2019)
    original = None
    if not smoke:
        original = pd.read_csv(HERE / "vertical_results.csv", dtype={"method": str})
        original = original.query(
            "period=='2019' and quality=='common' and offset_m==500"
        )
        original = original.set_index(["source", "method"])
    records, scores = [], {}
    for source, obs in methods(d, 500).items():
        values = {}
        for tag, series in forecasts.items():
            delta = series[:, use, 0] - series[:, use, 2]
            post = series[:, use, 0] * (1.0 - np.exp(-500 / 2200))
            for key, pred in ((tag, delta), (tag + "_post", post)):
                values[key] = sampler.score(pred - obs)[0]
                if original is not None and source in ("endpoint", "igra"):
                    old = "local" if source == "endpoint" else "igra"
                    np.testing.assert_allclose(
                        values[key][0],
                        original.loc[(old, key), "macro"],
                        rtol=0,
                        atol=5e-9,
                    )
        scores[source] = values.copy()
        for p, q in [
            ("continued", "continued_post"),
            ("111", "110"),
            ("111", "full_raw"),
            ("column_adaptive", "column_fixed"),
            ("column_adaptive", "111"),
            ("column_fixed", "111"),
        ]:
            if p in values and q in values:
                values[p + "-" + q] = values[p] - values[q]
        records.append(stats(values).assign(source=source))
    for source in ("interval", "stored", "igra"):
        diff = {k: scores[source][k] - v for k, v in scores["endpoint"].items()}
        records.append(stats(diff).assign(source=source + "-endpoint"))
    return pd.concat(records, ignore_index=True).assign(
        profiles=len(d), sites=d.station.nunique(), offset_m=500
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["integrate", "check", "score"])
    job = parser.parse_args().mode
    if job == "integrate":
        reconstruct()
        table(HERE / "profile_sensitivity.csv", reading_errors(series()))
    else:
        s = compare(series(), job == "check")
        print(
            s[s.name.isin(["continued", "continued-continued_post"])].to_string(
                index=False
            )
        )
        if job == "score":
            table(HERE / "profile_estimators.csv", s)
