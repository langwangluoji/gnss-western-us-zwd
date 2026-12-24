"""Compare receivers and profiles only as alternative scores for fixed sounding forecasts."""

import numpy as np
import pandas as pd
from match_sites import (
    HERE,
    OUT,
    PERIOD,
    LEVELS,
    source,
    sha,
    H,
    X,
    selected,
    EVIDENCE,
    dump,
)
from paired_daily import read, RECEIPT
from verification import Panel, save_table
from transfer_scores import TestPanel

BANDS = {
    "D1": (1, 1),
    "D1-7": (1, 7),
    "D30": (30, 30),
    "D90": (90, 90),
    "D1-30": (1, 30),
    "D1-90": (1, 90),
    "D31-90": (31, 90),
}
LABELS = ("S", "H", "G")
COMMON = ("season", "split", "gru", "persistence")


def load_region(reg, y):
    c = source(reg, y)
    if reg == "west":
        table = pd.read_csv(H / "frozen_outputs.csv").set_index("relative")
        arm = COMMON
        for name in ["meta.npz", "manifest.json", *(k + ".npy" for k in arm)]:
            p = c.path / name
            assert sha(p) == table.loc[p.relative_to(OUT).as_posix(), "sha256"]
        f = Panel(c)
    else:
        data = pd.concat(
            [pd.read_csv(X / (k + "_forecast.csv")) for k in ("core", "response")]
        )
        table = data[(data.year == y) & (data.panel == "east_sonde")].set_index("file")
        arm = (*COMMON, "project_early")
        for name in ["info.npz", *(k + ".npy" for k in arm)]:
            assert sha(c.path / name) == table.loc[name, "sha256"]
        f = TestPanel(c)
    z = selected()
    assert not (set(z[z.region == reg].receiver) & set(f.f["planned"]))
    return f, {k: f.pred(k).astype(float) for k in arm}


def score(y, predicted):
    assert y.ndim == 2 and y.shape[1] == 3
    eligible = np.isfinite(y).all(1)
    assert np.array_equal(eligible, np.isfinite(y).any(1))
    assert all(len(v) == len(y) - 90 and v.shape[1] == 90 for v in predicted.values())
    dates = np.lib.stride_tricks.sliding_window_view(y[1:], 90, axis=0)
    rows = []
    for name, (a, b) in BANDS.items():
        obs = dates[:, :, a - 1 : b]
        valid = np.isfinite(obs[:, 0])
        n = valid.sum(1)
        use = n * 5 >= 4 * (b - a + 1)
        if eligible.sum() < 60 or use.sum() < 10:
            continue
        values = np.nansum(obs, axis=2)[use] / n[use, None]
        s, h, g = values.T
        p = {
            k: np.sum(np.where(valid, v[:, a - 1 : b], 0.0), axis=-1, dtype=float)[use]
            / n[use]
            for k, v in predicted.items()
        }
        c = p["season"]
        inst = s - h
        time = h - g

        def rms(x):
            return np.sqrt(np.mean(x * x))

        facts = dict(
            endpoint=name,
            starts=int(use.sum()),
            days=int(eligible.sum()),
            SH_bias=inst.mean(),
            HG_bias=time.mean(),
            SG_bias=(s - g).mean(),
            SH_rms=rms(inst),
            HG_rms=rms(time),
            SG_rms=rms(s - g),
            SH_sq=np.mean(inst**2),
            HG_sq=np.mean(time**2),
            SG_sq=np.mean((s - g) ** 2),
            twice_product=2 * np.mean(inst * time),
        )
        assert (
            abs(
                facts["SG_sq"]
                - facts["SH_sq"]
                - facts["HG_sq"]
                - facts["twice_product"]
            )
            < 1.0e-8
        )
        for method, f in p.items():
            v = {}
            for label, t in zip(LABELS, values.T):
                err = f - t
                v[label + "_rmse"] = rms(err)
                v[label + "_bias"] = err.mean()
                v[label + "_mae"] = np.abs(err).mean()
                v[label + "_rmse_gain"] = rms(c - t) - rms(err)
                v[label + "_mse_gain"] = np.mean((c - t) ** 2 - err**2)
            v.update(
                SH_product=np.mean(2 * (f - c) * inst),
                HG_product=np.mean(2 * (f - c) * time),
                SH_gain=v["S_rmse_gain"] - v["H_rmse_gain"],
                HG_gain=v["H_rmse_gain"] - v["G_rmse_gain"],
            )
            assert abs(v["SH_product"] - v["S_mse_gain"] + v["H_mse_gain"]) < 1e-8
            assert abs(v["HG_product"] - v["H_mse_gain"] + v["G_mse_gain"]) < 1e-8
            rows.append(dict(model=method, **facts, **v))
    return rows


def annual_series(region, year, d):
    panel, pred = load_region(region, year)
    f = d[(d.panel == "assessment") & (d.region == region) & (d.year == year)]
    grid = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    result = []
    for (station, rx, radius), g in f.groupby(["station", "receiver", "radius"]):
        i = list(panel.names).index(station)
        y = g.set_index("date")[list(LABELS)].reindex(grid).to_numpy(dtype=float)
        keep = np.isfinite(y[:, 0])
        np.testing.assert_allclose(panel.y[keep, i], y[keep, 0], rtol=0, atol=1e-8)
        for row in score(y, {k: v[:, i] for k, v in pred.items()}):
            result.append(
                dict(
                    region=region,
                    year=year,
                    station=station,
                    receiver=rx,
                    radius=radius,
                    **row,
                )
            )
    return result


def summarize(table):
    labels = ["region", "endpoint", "model"]
    cols = [
        v
        for v in table
        if v == "twice_product" or v.startswith(("SH_", "HG_", "SG_", "S_", "H_", "G_"))
    ]
    assert cols and all(pd.api.types.is_numeric_dtype(table[v]) for v in cols)
    per_year = []
    average = []
    for radius, _ in LEVELS:
        s = table[table.radius <= radius]
        for key, z in s.groupby(labels):
            meta = dict(zip(labels, key), limit=radius)
            g = z.groupby("year")
            means = g[cols].mean()
            by_y = means.assign(
                sites=g.station.nunique(), records=g.starts.sum()
            ).reset_index()
            per_year.append(by_y.assign(**meta))
            # Deletion checks keep the same set of annual summaries. No extrapolation.
            remove = []
            for site in z.station.unique():
                sub = z[z.station != site]
                if sub.year.nunique() < len(means):
                    continue
                v = (
                    sub.groupby("year")[
                        ["S_rmse_gain", "H_rmse_gain", "G_rmse_gain", "SG_rms"]
                    ]
                    .mean()
                    .mean()
                )
                remove.append(v)
            omitted = pd.DataFrame(remove)
            extras = {}
            for k in omitted.columns:
                extras[k + "_min"] = omitted[k].min()
                extras[k + "_max"] = omitted[k].max()
            average.append(
                dict(
                    **meta,
                    **means.mean().to_dict(),
                    sites=z.station.nunique(),
                    site_years=len(z),
                    records=int(z.starts.sum()),
                    years=len(means),
                    expected_years=len(PERIOD[key[0]]),
                    deletions=len(remove),
                    **extras,
                )
            )
    if not average:
        raise RuntimeError("No eligible matched measurements")
    return pd.concat(per_year, ignore_index=True), pd.DataFrame(average)


def validate_summary(z):
    np.testing.assert_allclose(
        z.SG_sq, z.SH_sq + z.HG_sq + z.twice_product, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        z.S_mse_gain - z.G_mse_gain, z.SH_product + z.HG_product, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        z.S_rmse_gain - z.G_rmse_gain, z.SH_gain + z.HG_gain, atol=1e-7, rtol=0
    )
    assert z.years.le(z.expected_years).all()


def run():
    data = read()
    rows = []
    for region in PERIOD:
        for year in PERIOD[region]:
            rows.extend(annual_series(region, year, data))
            print(region, year, len(rows), flush=True)
    table = pd.DataFrame(rows)
    by, avg = summarize(table)
    validate_summary(avg)
    files = {
        name: sha(save_table(t, name, EVIDENCE))
        for name, t in [("station_scores", table), ("annual", by), ("means", avg)]
    }
    validate_summary(pd.read_csv(EVIDENCE / "means.csv"))
    dump(
        dict(
            inputs=sha(RECEIPT),
            scores=files,
            code=sha(HERE / "matched_scores.py"),
            west=sha(H / "release_receipt.json"),
            east=sha(X / "release_receipt.json"),
        ),
        EVIDENCE / "results.json",
    )
    print(
        avg.query("model=='split' and limit==10")[
            [
                "region",
                "endpoint",
                "sites",
                "years",
                "S_rmse_gain",
                "H_rmse_gain",
                "G_rmse_gain",
                "SH_rms",
                "HG_rms",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
