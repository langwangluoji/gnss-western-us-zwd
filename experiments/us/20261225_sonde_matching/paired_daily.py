"""Preserve the daily launch pair, and sample the same two GNSS product hours."""

import json
from functools import lru_cache
import numpy as np
import pandas as pd
from match_sites import OUT, PREV, HERE, DIR, PERIOD, selected, sha, dump, EVIDENCE
from verification import save_table

STORE = DIR / "daily.csv"
RECEIPT = EVIDENCE / "sample.json"


def previous():
    return dict(
        west=OUT / "soundings" / "igra_daily.csv",
        east=PREV / "observed_sondes" / "daily.csv",
        local_west=OUT / "column_checks" / "matched.csv",
        local_east=PREV / "observed_sondes" / "joined.csv",
    )


def reducer():
    d = json.loads((HERE / "receiver_inputs.json").read_bytes())
    assert d["source"] == sha(HERE / "receiver_sources.csv")
    assert d["qc"] == sha(HERE / "receiver_qc.csv")
    assert d["map"] == sha(HERE / "selection.json")
    assert d["adapter"] == sha(HERE / "receiver.py")
    return pd.read_csv(HERE / "receiver_qc.csv", dtype={"station": str}).set_index(
        ["station", "year"]
    )


@lru_cache(maxsize=4)
def pairs(name):
    source = previous()[name]
    if name.startswith("local_"):
        d = pd.read_csv(source, parse_dates=["nominal", "release"])
        criteria = (
            d.status.eq("pass")
            & d.qc.eq("pass")
            & d.same_surface.eq(True)
            & d.ZWD.notna()
        )
        if "valid_local" in d:
            criteria &= d.valid_local.eq(True)
        d = d[
            criteria & d.minutes.between(-120, 30) & d.nominal.dt.hour.isin([0, 12])
        ].copy()
        d["date"] = d.release.dt.normalize()
        assert not d.duplicated(["station", "release"]).any()
        z = (
            d.groupby(["station", "date"])
            .agg(
                z=("integral", "mean"),
                local=("ZWD", "mean"),
                joined=("joined", "mean"),
                partial=("partial", "mean"),
                lo=("release", "min"),
                hi=("release", "max"),
                n=("release", "size"),
            )
            .reset_index()
        )
        gap = (z.hi - z.lo) / pd.Timedelta(hours=1)
        return z[z.n.eq(2) & gap.between(8, 16) & z.date.dt.year.between(2014, 2019)]
    f = pd.read_csv(source, parse_dates=["date", "lo", "hi"])
    if "region" in f:
        f = f[f.region == name]
    return f[(f["case"] == "pair") & f.date.dt.year.isin(PERIOD[name])].drop(
        columns=["case", "region"], errors="ignore"
    )


def matched(d, day, hour, y):
    """Return all valid release pairs with explicit GNSS gaps."""
    assert np.all(d.n == 2)
    a = d.reset_index(drop=True).copy()
    assert np.all(a.date.dt.year == y) and not a.date.duplicated().any()
    assert np.all(a.lo.dt.normalize() == a.date) and np.all(
        a.hi.dt.normalize() == a.date
    )
    gap = (a.hi - a.lo) / pd.Timedelta(hours=1)
    assert gap.between(8, 16).all()
    k = a.date.dt.dayofyear.to_numpy() - 1
    a["G"] = day[k].astype(float)
    h1 = hour[k, a.lo.dt.hour.to_numpy()].astype(float)
    h2 = hour[k, a.hi.dt.hour.to_numpy()].astype(float)
    a["H"] = (h1 + h2) / 2
    a["S"] = a.z.astype(float)
    a["H1"] = h1
    a["H2"] = h2
    a["offset_min"] = ((a.lo.dt.minute + a.hi.dt.minute) / 2 - 30).astype(float)
    a["common"] = np.isfinite(a.G) & np.isfinite(a.H)
    assert np.isfinite(a.S).all()
    return a


def raw_summary(d, labels):
    rows = []
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            v = (d[left] - d[right]).to_numpy()
            assert v.size and np.isfinite(v).all()
            rows.append(
                dict(
                    left=left,
                    right=right,
                    pairs=len(d),
                    mean=v.mean(),
                    median=np.median(v),
                    sd=np.std(v),
                    mae=np.abs(v).mean(),
                    rmse=np.sqrt(np.mean(v**2)),
                    q95_abs=np.quantile(np.abs(v), 0.95),
                )
            )
    return rows


def prepare():
    station = selected()
    qc = reducer()
    data = []
    counts = []
    for row in station.itertuples():
        for label in (row.region, "local_" + row.region):
            d = pairs(label)
            d = d[d.station == row.sonde]
            if label.startswith("local_") and d.empty:
                continue
            for yr in PERIOD[row.region] if label == row.region else range(2014, 2020):
                subset = d[d.date.dt.year == yr]
                summary = qc.loc[(row.receiver, yr)]
                f = DIR / f"{row.receiver}_{yr}.npz"
                assert sha(f) == summary.data
                with np.load(f) as archive:
                    a = matched(subset, archive["daily"], archive["hours"], yr)
                group = "historical" if label != row.region else "assessment"
                key = dict(
                    station=row.sonde,
                    receiver=row.receiver,
                    year=yr,
                    panel=group,
                    region=row.region,
                    radius=row.radius,
                )
                counts.append(
                    dict(
                        **key,
                        archive=int(summary.archive),
                        pairs=len(a),
                        day=int(a.G.notna().sum()),
                        timed=int(a.H.notna().sum()),
                        common=int(a.common.sum()),
                    )
                )
                if len(a):
                    data.append(a.assign(**key))
    samples = pd.concat(data, ignore_index=True)
    assert not samples.duplicated(["panel", "station", "date"]).any()
    d = samples[samples.common].copy()
    assert np.isfinite(d[["G", "S", "H"]]).all().all()
    d.to_csv(STORE, index=False, lineterminator="\n")
    bysite = save_table(pd.DataFrame(counts), "pair_counts", EVIDENCE)
    stats = []
    for (panel, region, st, receiver, y), sub in d.groupby(
        ["panel", "region", "station", "receiver", "year"]
    ):
        cols = ["S", "H", "G"]
        if panel == "historical":
            cols += ["local", "joined", "partial"]
        for v in raw_summary(sub, cols):
            stats.append(
                dict(
                    panel=panel,
                    region=region,
                    station=st,
                    receiver=receiver,
                    year=y,
                    **v,
                )
            )
    ratios = save_table(pd.DataFrame(stats), "sample_differences", EVIDENCE)
    out = dict(
        sample=sha(STORE),
        counts=sha(bysite),
        raw=sha(ratios),
        receiver=sha(HERE / "receiver_inputs.json"),
        files={k: sha(v) for k, v in previous().items()},
        matched=len(d),
        method=sha(HERE / "paired_daily.py"),
    )
    dump(out, RECEIPT)
    print(
        pd.DataFrame(counts)
        .groupby(["panel", "region"])[["pairs", "day", "timed", "common"]]
        .sum()
    )


def read():
    d = json.loads(RECEIPT.read_bytes())
    assert d["sample"] == sha(STORE) and d["receiver"] == sha(
        HERE / "receiver_inputs.json"
    )
    assert d["method"] == sha(HERE / "paired_daily.py")
    data = pd.read_csv(
        STORE,
        parse_dates=["date"],
        dtype={"station": str, "receiver": str},
        float_precision="round_trip",
    )
    assert len(data) == d["matched"]
    return data


if __name__ == "__main__":
    prepare()
