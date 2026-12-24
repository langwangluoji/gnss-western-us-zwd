"""One issue with product latency. All predictive coefficients are the original western ones."""

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
FIRST_STUDY = HERE.parent / "20261224_horizon90"
sys.path.insert(0, str(FIRST_STUDY))
from daily import GF, T0, dump, sha, timeidx
from recent2026 import NG, CUT, END, file, recorded
from products import FIRST, ngl_one, properties, xyz
from freeze import require_seal
from compare import windows
from state import state, source
from season import xy
from separation import climatology
from spec import BANDS, PRIMARY, Case
from probability import intervals, read

ROOT = GF / "prospective"
INPUT = ROOT / "reference_snapshot.npz"
RESULT = ROOT / "forecast"
ORIGIN = timeidx("2026-12-24")
FIRST_VALID = "2026-12-25"
LAST_VALID = "2027-03-24"
METHODS = ("split", "season", "harmonic", "gru")
GROUPS = ("original", "additional", "balloon")
MANIFEST = HERE / "issue.json"
MODES = ("prospective", "nominal")


def stamp():
    return dt.datetime.now(tz=dt.timezone.utc)


def dates(o):
    return pd.date_range(T0 + pd.Timedelta(days=int(o) + 1), periods=90)


def info(path):
    return json.loads(path.read_bytes())


def prepare():
    require_seal()
    if INPUT.exists():
        assert sha(INPUT) == info(HERE / "reference.json")["cache"]
        return
    jobs = []
    entries = recorded()
    refs = properties("references")
    frozen = pd.read_csv(FIRST_STUDY / "input_ngl.csv")
    identity = frozen[frozen.role == "references26"].set_index("site")
    assert len(refs) == len(identity) == 182
    for r in refs.itertuples():
        a = entries["references26", r.station]
        assert a["status"] == str(identity.loc[r.station, "status"])
        p = None
        if a["status"] == "200":
            p = NG / "references26" / f"{r.station}.2026.trop.zip"
            assert a["sha256"] == identity.loc[r.station, "sha256"]
        jobs.append(
            (
                "references26",
                r.station,
                2026,
                xyz(r.lat, r.lon, r.height),
                p,
                a["sha256"],
            )
        )
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(ngl_one, jobs))
    z = np.column_stack([v[0] for v in out])
    hours = np.stack([v[3] for v in out], axis=1)
    with np.load(file("references")) as u:
        np.testing.assert_array_equal(refs.station.to_numpy(), u["names"])
        np.testing.assert_equal(z[: END - CUT], u["z"])
        np.testing.assert_equal(hours[: END - CUT], u["recent"])
    last = int(np.flatnonzero(np.isfinite(z).any(1))[-1]) + CUT
    assert last < ORIGIN and not np.isfinite(hours[last - CUT + 1 :]).any()
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(
        INPUT,
        names=refs.station.to_numpy(dtype=str),
        z=z[: ORIGIN + 1 - CUT],
        recent=hours[: ORIGIN + 1 - CUT],
    )
    stats = pd.DataFrame(
        dict(
            day=pd.date_range("2026-01-01", periods=ORIGIN + 1 - CUT),
            valid_station_days=np.isfinite(z[: ORIGIN + 1 - CUT]).sum(1),
        )
    )
    stats.iloc[-31:].to_csv(HERE / "daily_support.csv", index=False)
    doc = dict(
        cache=sha(INPUT),
        manifest=sha(FIRST_STUDY / "input_ngl.csv"),
        sources=len(refs),
        archives=sum(p[4] is not None for p in jobs),
        last=last,
        last_observation=(T0 + pd.Timedelta(days=last)).date().isoformat(),
        valid_at_last=int(np.isfinite(z[last - CUT]).sum()),
        nominal_gap=ORIGIN - last,
        as_of=stamp().isoformat(),
    )
    dump(doc, HERE / "reference.json")
    print(doc, flush=True)


def network(tag, offset, ids=None):
    assert tag in GROUPS and offset in (ORIGIN, info(HERE / "reference.json")["last"])
    r, z, h = source("ngl", FIRST, 2025)
    record = info(HERE / "reference.json")
    assert sha(INPUT) == record["cache"]
    with np.load(INPUT) as d:
        np.testing.assert_array_equal(d["names"], r.station)
        z = np.concatenate([z, d["z"][: offset + 1 - CUT]])
        h = np.concatenate([h, d["recent"][: offset + 1 - CUT]])
    c = Case(tag, 2026)
    q = c.query()
    keep = cdist(xy(r), xy(q)).min(1) >= (2.0 if c.soundings else 0.0)
    if ids is not None:
        q = q.iloc[ids].reset_index(drop=True)
    r = r[keep].reset_index(drop=True)
    assert len(z) == len(h) == offset + 1 and set(r.station).isdisjoint(q.station)
    return z[:, keep], h[:, keep], r, q


def forecast(m, tag, offset, ids=None):
    z, h, r, q = network(tag, offset, ids)
    f = state(z, h, r, q, np.array([offset]), CUT)
    f.update(climatology(f, z[:CUT], r, q))
    assert len(f["mu"]) == 91 and int(f["cut"]) == CUT
    pred = {k: v[0].copy() for k, v in m.results(f, z, h, r, q, METHODS, 2022)}
    for k in METHODS:
        u = pred[k]
        assert u.shape == (len(q), 90) and np.isfinite(u).all() and u.min() >= 0.0
    if offset == ORIGIN:
        assert int(f["ref_count"][0]) == 0
        np.testing.assert_allclose(
            pred["split"][:, :3], pred["harmonic"][:, :3], atol=0.0002
        )
    scale = windows(f["scale"])[0]
    records = dict(
        stations=len(q),
        planned=len(r),
        eligible=len(f["refs"]),
        active=int(f["ref_count"][0]),
        considered_last_month=int(np.isfinite(z[-30:]).any(1).sum()),
    )
    return q, pred, scale, records


def summaries(pred, scale, law):
    total = next(iter(pred.values())).shape[0]
    labels = [(k, *BANDS[k]) for k in PRIMARY]
    labels.extend(
        (f"week{i}", lo, min(90, lo + 6)) for i, lo in enumerate(range(1, 91, 7), 1)
    )
    out = []
    for name, a, b in labels:
        block = slice(a - 1, b)
        row = dict(period=name, first=a, last=b, days=b - a + 1)
        vals = {k: v[:, block].mean(1, dtype="f8") for k, v in pred.items()}
        sd = scale[:, block].mean(1, dtype="f8")
        for level in [50, 90]:
            if name in PRIMARY:
                lo, hi = intervals(law, name, vals["split"], sd, level)
            else:
                lo = hi = np.full(total, np.nan)
            row[f"split_lo{level}"] = lo
            row[f"split_hi{level}"] = hi
        out.append(pd.DataFrame(dict(**row, **vals)))
    return out


def tables(q, pred, scale, law, tag, mode, offset):
    days = dates(offset)
    site = q[["station", "lat", "lon", "height"]].copy()
    site["panel"] = tag
    site["record"] = mode
    site["last_reference_day"] = info(HERE / "reference.json")["last_observation"]
    site.rename(columns={"height": "height_m"}, inplace=True)
    daily = []
    for j, day in enumerate(days):
        d = site.copy()
        d["lead"] = j + 1
        d["valid_day"] = day.date().isoformat()
        for k in METHODS:
            d[k] = pred[k][:, j].astype(float)
        for level in (50, 90):
            lo, hi = intervals(
                law,
                "D" + str(j + 1),
                d.split.to_numpy(),
                scale[:, j].astype(float),
                level,
            )
            d[f"split_lo{level}"] = lo
            d[f"split_hi{level}"] = hi
        daily.append(d)
    sums = []
    for frame in summaries(pred, scale, law):
        frame["start"] = days[int(frame["first"].iloc[0]) - 1].date().isoformat()
        frame["end"] = days[int(frame["last"].iloc[0]) - 1].date().isoformat()
        sums.append(pd.concat([site.reset_index(drop=True), frame], axis=1))
    keys = ["panel", "station"]
    return (
        pd.concat(daily).sort_values([*keys, "lead"]),
        pd.concat(sums).sort_values([*keys, "first", "last", "period"]),
    )


def issue():
    import torch
    from forecast import Model, model_version

    torch.set_num_threads(3)
    base = require_seal()
    assert not MANIFEST.exists() and stamp() < dt.datetime.fromisoformat(
        FIRST_VALID + "T00:00:00+00:00"
    )
    assert (
        dates(ORIGIN)[0].date().isoformat() == FIRST_VALID
        and dates(ORIGIN)[-1].date().isoformat() == LAST_VALID
    )
    last = info(HERE / "reference.json")["last"]
    m = Model()
    law = read("split")
    RESULT.mkdir(exist_ok=True, parents=True)
    export = {}
    panels = []
    for key, t in zip(MODES, [ORIGIN, last]):
        results = []
        for group in GROUPS:
            q, pred, scale, meta = forecast(m, group, t)
            panels.append(
                dict(
                    record=key,
                    group=group,
                    origin=str((T0 + pd.Timedelta(days=t)).date()),
                    **meta,
                )
            )
            results.append(tables(q, pred, scale, law, group, key, t))
        for name, blocks in zip(["daily", "weeks_and_windows"], zip(*results)):
            p = RESULT / (key + "_" + name + ".csv")
            df = pd.concat(blocks, ignore_index=True)
            assert len(df) == (90 if name == "daily" else 18) * 341
            df.to_csv(
                p,
                index=False,
                float_format="%.8f",
                encoding="utf-8-sig",
                lineterminator="\n",
            )
            export[p.name] = dict(rows=len(df), sha256=sha(p), bytes=p.stat().st_size)
            print(p.name, len(df), flush=True)
    assert stamp() < dt.datetime.fromisoformat(FIRST_VALID + "T00:00:00+00:00")
    doc = dict(
        protocol=sha(HERE / "plan.json"),
        implementation=sha(HERE / "snapshot.py"),
        original_study=base,
        model=model_version(),
        issued_utc=stamp().isoformat(),
        prospective=[FIRST_VALID, LAST_VALID],
        no_future_update=True,
        source=sha(HERE / "reference.json"),
        verification="pending actual dates",
        files=export,
        panels=panels,
    )
    dump(doc, MANIFEST)


def audit():
    import torch
    from forecast import Model, model_version

    torch.set_num_threads(3)
    require_seal()
    m = Model()
    doc = info(MANIFEST)
    assert doc["protocol"] == sha(HERE / "plan.json") and doc["implementation"] == sha(
        HERE / "snapshot.py"
    )
    assert (
        doc["source"] == sha(HERE / "reference.json")
        and doc["model"] == model_version()
    )
    assert dt.datetime.fromisoformat(doc["issued_utc"]) < dt.datetime.fromisoformat(
        FIRST_VALID + "T00:00:00+00:00"
    )
    for name, item in doc["files"].items():
        assert sha(RESULT / name) == item["sha256"]
    checks = []
    for mode, t in zip(MODES, [ORIGIN, info(HERE / "reference.json")["last"]]):
        daily = pd.read_csv(RESULT / (mode + "_daily.csv"))
        bands = pd.read_csv(RESULT / (mode + "_weeks_and_windows.csv"))
        assert daily.groupby(["panel", "station"]).size().eq(90).all()
        assert (daily.split_lo90 <= daily.split_lo50).all() and (
            daily.split_hi50 <= daily.split_hi90
        ).all()
        for tag in GROUPS:
            d = daily.loc[daily.panel == tag].copy()
            w = bands.loc[bands.panel == tag]
            assert (
                d.valid_day.min() == dates(t)[0].date().isoformat()
                and d.valid_day.max() == dates(t)[-1].date().isoformat()
            )
            for _, group in w.groupby("period"):
                lo, hi = group.iloc[0][["first", "last"]]
                actual = (
                    d[d.lead.between(lo, hi)].groupby("station")[list(METHODS)].mean()
                )
                expected = group.set_index("station")[list(METHODS)]
                np.testing.assert_allclose(
                    actual.loc[expected.index], expected, atol=2.0e-8, rtol=0.0
                )
            ids = np.arange(0, d.station.nunique(), 11)
            q, pred, _, _ = forecast(m, tag, t, ids)
            for k in METHODS:
                matrix = (
                    d.pivot(index="station", columns="lead", values=k)
                    .loc[q.station]
                    .to_numpy()
                )
                error = np.abs(matrix - pred[k])
                assert np.isfinite(error).all() and error.max() < 0.005
                checks.append(
                    dict(
                        record=mode,
                        panel=tag,
                        method=k,
                        count=error.size,
                        max_mm=error.max(),
                    )
                )
    out = pd.DataFrame(checks)
    out.to_csv(HERE / "replay.csv", index=False, float_format="%.9f")
    print(out["count"].sum(), out.max_mm.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="+", choices=["prepare", "issue", "audit"])
    a = p.parse_args()
    for action in a.steps:
        {"prepare": prepare, "issue": issue, "audit": audit}[action]()
