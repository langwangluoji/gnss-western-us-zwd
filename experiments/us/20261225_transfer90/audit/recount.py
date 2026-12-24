"""Rebuild the frozen summaries by day slices, without the original metric routines."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(X))
from transfer_setup import ROOT, dump, sha
from casework import frames
from observations import cache
from spec import BANDS
from embargo import require_release

RESULTS = X / "evidence"
OBS = ROOT / "observed_sondes"
KEYS = ["panel", "year", "model", "endpoint"]


def table(k):
    return pd.read_csv(RESULTS / (k + ".csv"))


def daily(c, sites):
    dates = pd.date_range(f"{c.year}-01-01", f"{c.year}-12-31")
    if c.soundings:
        v = pd.read_csv(OBS / "daily.csv", parse_dates=["date"])
        v = v[(v["case"] == "pair") & (v.region == c.region)]
        assert not v.duplicated(["station", "date"]).any()
        if len(v):
            assert v.n.eq(2).all()
        return (
            v.pivot(index="date", columns="station", values="z")
            .reindex(index=dates, columns=sites)
            .values.astype("f8")
        )
    p = cache(c.region, "target")
    with np.load(p) as f:
        ep = pd.Timestamp("2000-01-01") + pd.Timedelta(days=int(f["start"]))
        z = pd.DataFrame(
            f["z"], index=pd.date_range(ep, periods=len(f["z"])), columns=f["names"]
        )
        assert set(sites) == set(z.columns)
        return z.loc[dates, sites].to_numpy(dtype="f8")


def points(c, model):
    f = np.load(c.path / (model + ".npy"), mmap_mode="r")
    if f.ndim == 2:
        if model == "persistence":
            return np.repeat(f[:, :, None], 90, axis=-1)
        return np.stack([f[j : j + len(c.orig)] for j in range(1, 91)], axis=2)
    if f.shape[-1] == 7:
        a = points(c, "season")
        a[:, :, :7] = f
        return a
    return f


def manual(y, p, soundings, a, b):
    n = len(y) - 90
    data = np.stack([y[j : j + n] for j in range(a, b + 1)], axis=-1)
    good = np.isfinite(data)
    tally = good.sum(-1)
    use = 5 * tally >= 4 * (b - a + 1)
    stations = (np.isfinite(y).sum(0) >= (60 if soundings else 180)) & (
        use.sum(0) >= (10 if soundings else 30)
    )
    error = np.nansum(p[:, :, a - 1 : b] - data, axis=-1, dtype="f8") / np.maximum(
        1, tally
    )
    error[~use] = np.nan
    e = error[:, stations]
    if e.size == 0:
        return dict(
            sites=0, records=0, rmse=np.nan, bias=np.nan, mae=np.nan, mse=np.nan
        )
    sq = np.nanmean(e**2, 0)
    return dict(
        sites=int(stations.sum()),
        records=int(np.isfinite(e).sum()),
        rmse=float(np.sqrt(sq).mean()),
        mae=float(np.nanmean(np.abs(e), 0).mean()),
        bias=float(np.nanmean(e, 0).mean()),
        mse=float(sq.mean()),
    )


def verify(table_, test, fields):
    assert len(table_) == len(test)
    joined = table_.merge(test, on=KEYS, validate="one_to_one")
    assert len(joined) == len(test)
    largest = 0.0
    for f in fields:
        v = joined[f + "_x"]
        y = joined[f + "_y"]
        assert v.isna().equals(y.isna())
        delta = (v - y).abs().max()
        tol = 1.0e-8 if f not in ["records", "sites"] else 0.0
        assert delta <= tol, (f, delta)
        largest = max(largest, delta)
    return float(largest)


def hypothesis(actual):
    k = actual.query("panel in ['east_target','japan_target'] and endpoint=='D31-90'")
    x = k.pivot(index="year", columns=["model", "panel"], values="rmse")
    gain = (x["season"] - x["gru"])[["east_target", "japan_target"]].to_numpy()
    p = (
        table("primary_intervals")
        .query("family=='replication' and mode=='combined' and block==90")
        .sort_values("panel")
    )
    np.testing.assert_allclose(gain.mean(0), p.gain, atol=1.0e-8, rtol=0.0)
    assert np.array_equal((gain > 0).sum(0), p.positive)
    draws = []
    for signs in product([-1, 1], repeat=9):
        statistic = np.abs(
            np.sum(np.array(signs)[:, None] * gain, axis=0)
        ) / np.linalg.norm(gain, axis=0)
        draws.append(statistic)
    dr = np.array(draws)
    pv = (dr.max(1)[:, None] >= dr[-1] - 1.0e-12).mean(0)
    np.testing.assert_allclose(pv, p.flip_max_p, atol=1.0e-8, rtol=0.0)
    return {
        "regions": p.panel.tolist(),
        "mean_gain": gain.mean(0).tolist(),
        "enumerated": len(draws),
        "maximum_statistic_p": pv.tolist(),
    }


def other():
    docs = ["profile_receipt", "summary_receipt"]
    for k in docs:
        d = json.loads((RESULTS / (k + ".json")).read_bytes())
        if isinstance(d, dict):
            for tag, r in d.items():
                assert sha(OBS / (tag + ".csv")) == r["sha256"]
        else:
            for item in d:
                assert sha(ROOT / "scoring" / item["file"]) == item["sha256"]
    japan = table("availability").query("panel=='japan_sonde' and sample=='pair'")
    assert (
        len(japan) == 9
        and japan.eligible.eq(0).all()
        and "japan_sonde" not in table("windows").panel.values
    )
    for name in ["correction_years", "time_components"]:
        d = table(name)
        np.testing.assert_allclose(
            d.calendar + d.week + d.remainder + d.late, d.total, atol=3e-7, rtol=0
        )
    return int(japan.observations.sum())


def main():
    config = {"release": require_release(), "japan_pairs": other()}
    regular = table("annual")
    extra = table("time_years")
    results = [[], []]
    week = []
    for c in frames():
        y = daily(c, c.query().station)
        assert len(y) == len(c.orig) + 90
        for i, ref in enumerate((regular, extra)):
            subset = ref[(ref.panel == c.key) & (ref.year == c.year)]
            for name, v in subset.groupby("model"):
                p = points(c, name)
                assert np.isfinite(p).all()
                for r in v.itertuples():
                    z = manual(y, p, c.soundings, *BANDS[r.endpoint])
                    results[i].append(
                        dict(
                            panel=c.key,
                            year=c.year,
                            model=name,
                            endpoint=r.endpoint,
                            **z,
                        )
                    )
                if name in ("project_early", "split", "season", "gru"):
                    for a in range(1, 91, 7):
                        b = min(90, a + 6)
                        week.append(
                            dict(
                                panel=c.key,
                                year=c.year,
                                model=name,
                                start=a,
                                stop=b,
                                **manual(y, p, c.soundings, a, b),
                            )
                        )
        print(c.path.name, len(results[0]), len(results[1]), flush=True)
    for i, (ref, tag) in enumerate([(regular, "annual"), (extra, "time_years")]):
        check = pd.DataFrame(results[i])
        names = ["sites", "records", "rmse", "mae", "bias"] + ([] if i else ["mse"])
        error = verify(ref, check, names)
        config[tag] = dict(rows=len(check), fields=names, max_error=error)
        if i == 0:
            config["replication"] = hypothesis(check)
    d = pd.DataFrame(week)
    keys = ["panel", "model", "start", "stop"]
    g = d.groupby(keys)
    reg = g[["rmse", "mae", "bias"]].mean()
    reg["records"] = g.records.sum()
    val = table("weekly")
    val = val[val.model.isin(d.model.unique())]
    j = val.merge(reg.reset_index(), on=keys, validate="one_to_one")
    assert len(j) == len(reg) == len(val)
    err = 0.0
    for field in ["rmse", "mae", "bias", "records"]:
        x = (j[field + "_x"] - j[field + "_y"]).abs().max()
        assert x < 1.0e-8
        err = max(err, x)
    config["weekly"] = dict(rows=len(j), max_error=float(err))
    config["code"] = sha(Path(__file__))
    dump(config, HERE / "verification.json")
    print(config)


if __name__ == "__main__":
    main()
