"""Hold a forecast's point fixed and match the error law to reference-data age."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from casework import Frame
from transfer_setup import REGIONS, YEARS, HERE, SEED, sha
from transfer_scores import TestPanel, chosen, EVIDENCE
from temporal_law import load
from intervals import blocks, combine, intervals
from probability import values
from resampling import station_stat
from verification import save_table
from compare import windows
from spec import BANDS

AGES = (0, 1, 3, 7, 12)
OFFSET = max(AGES)
DAYS = {f"D{j}": (j, j) for j in [1, 2, 3, 4, 5, 6, 7, 30, 90]}
PERIODS = {k: BANDS[k] for k in ("D1-7", "D1-30", "D1-90", "D31-90")}
FIELDS = ("crps", "cover50", "width50", "is50", "cover90", "width90", "is90")
CONTRAST = ("crps", "is90")
CHECKS = HERE / "age_inputs.csv"


def carried(issued, base, delay):
    """At t the latest issued path is t-delay. Only the first 7 leads carry a response."""
    assert delay in AGES and len(issued) == len(base) > OFFSET
    y = base[OFFSET:].copy()
    assert y.shape[-1] == 90
    k = max(0, 7 - delay)
    if k:
        y[..., :k] = issued[OFFSET - delay : len(issued) - delay, :, delay:7]
    return y


def laws(name, delay):
    if name in DAYS:
        lead = DAYS[name][0] + delay
        age = ("projection", f"D{lead}") if lead <= 7 else ("anchor", name)
    else:
        assert name in PERIODS and delay in (0, OFFSET)
        age = ("projection" if delay == 0 else "anchor", name)
    return {"fresh": ("projection", name), "age": age, "calendar": ("anchor", name)}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def inventory():
    assert chosen() == "project_early"
    grid, _ = load()
    rows = []
    for region in REGIONS:
        for year in YEARS:
            c = Frame(region, "target", year)
            base, issued = c.read("anchor"), c.read(chosen())
            np.testing.assert_array_equal(base, c.read("season"))
            if issued.shape[-1] == 90:
                np.testing.assert_array_equal(base[..., 7:], issued[..., 7:])
            for d in AGES:
                y = carried(issued, base, d)
                assert np.isfinite(y).all() and np.all(y >= 0)
                if d:
                    np.testing.assert_array_equal(
                        base[OFFSET:, :, : 90 - d], base[OFFSET - d : -d, :, d:]
                    )
                if d >= 7:
                    np.testing.assert_array_equal(y, base[OFFSET:])
                rows.append(
                    dict(
                        panel=c.key,
                        year=year,
                        delay=d,
                        rows=len(y),
                        sites=y.shape[1],
                        values=y.size,
                        sha256=digest(y),
                    )
                )
    assert np.array_equal(grid["projection"]["q"][7:90], grid["anchor"]["q"][7:90])
    return pd.DataFrame(rows)


def average(x, mask):
    n = mask.sum(0)
    v = np.where(mask, x, 0.0).sum(0, dtype="f8")
    return np.mean(v[n > 0] / n[n > 0])


def surface(p, grid):
    base, issued = p.pred("anchor"), p.pred(chosen())
    y = p.yday[OFFSET:]
    valid = np.isfinite(y)
    s = windows(p.scale)[OFFSET:]
    results = []
    point = draws = None
    for d in AGES:
        mu = carried(issued, base, d)
        for name, (a, b) in (DAYS | (PERIODS if d in (0, OFFSET) else {})).items():
            z = slice(a - 1, b)
            mask = valid[..., z]
            n = mask.sum(-1)
            ok = n >= 0.8 * (b - a + 1)
            ok &= ((p.nobs >= 180) & (ok.sum(0) >= 30))[None, :]
            assert ok.any()

            def reduce(v):
                return (
                    np.where(mask, v[..., z], 0).sum(-1, dtype="f8") / np.maximum(1, n)
                )[ok]

            mean, obs, scale = reduce(mu), reduce(y), reduce(s)
            indices = np.where(ok)[1]
            counts = np.bincount(indices, minlength=p.m)
            weights = 1.0 / counts[indices] / (counts > 0).sum()
            mse = np.bincount(indices, weights=(mean - obs) ** 2, minlength=p.m)
            rmse = np.sqrt(mse[counts > 0] / counts[counts > 0]).mean()
            rec = dict(
                panel=p.case.key,
                year=p.year,
                delay=d,
                endpoint=name,
                sites=int((counts > 0).sum()),
                records=int(ok.sum()),
                rmse=rmse,
            )
            data = {}
            cache = {}
            for kind, (key, lead) in laws(name, d).items():
                if (key, lead) not in cache:
                    cache[key, lead] = values(
                        grid[key], lead, mean, scale, obs, "empirical"
                    )
                vals = data[kind] = cache[key, lead]
                results.append(
                    dict(
                        **rec,
                        law=kind,
                        **{f: (vals[f] * weights).sum() for f in FIELDS},
                    )
                )
            if d == OFFSET and name == "D1":
                arr = np.zeros((*ok.shape, len(CONTRAST)), dtype="f8")
                arr[ok] = np.column_stack(
                    [data["fresh"][f] - data["age"][f] for f in CONTRAST]
                )
                point = np.array([average(v, ok) for v in arr.transpose(2, 0, 1)])
                draws = station_stat(
                    arr,
                    np.broadcast_to(ok[..., None], arr.shape),
                    blocks(p.year, len(ok)),
                    root=False,
                )
    return results, point, draws


def verify():
    from embargo import require_release

    require_release()
    pd.testing.assert_frame_equal(inventory(), pd.read_csv(CHECKS))
    grid, _ = load()
    series, annual, samples, keys = [], [], [], []
    for region in REGIONS:
        pts, sim = [], []
        for year in YEARS:
            p = TestPanel(Frame(region, "target", year))
            rows, point, draws = surface(p, grid)
            series.extend(rows)
            pts.append(point)
            sim.append(draws)
        print(region, np.mean(pts, axis=0), flush=True)
        annual.append(np.stack(pts))
        samples.append(combine(annual[-1], np.stack(sim), SEED + 90)["combined"])
        keys.extend((region + "_target", f) for f in CONTRAST)
    out = pd.DataFrame(keys, columns=["panel", "metric"])
    for k, v in intervals(
        np.concatenate(annual, axis=1), np.concatenate(samples, axis=1)
    ).items():
        out[k] = v
    out["delay"] = OFFSET
    out["endpoint"] = "D1"
    out["baseline"] = "fresh"
    out["alternative"] = "age"
    yearly = pd.DataFrame(series)
    g = yearly.groupby(["panel", "delay", "endpoint", "law"])
    mean = g[["rmse", *FIELDS]].mean()
    mean["site_years"] = g.sites.sum()
    mean["records"] = g.records.sum()
    mean["years"] = g.year.nunique()
    assert mean.years.eq(len(YEARS)).all()
    save_table(yearly, "age_years", EVIDENCE)
    save_table(mean.reset_index(), "age_results", EVIDENCE)
    save_table(out, "age_contrasts", EVIDENCE)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["inventory", "verify"])
    args = ap.parse_args()
    if args.action == "inventory":
        t = inventory()
        if CHECKS.exists():
            pd.testing.assert_frame_equal(t, pd.read_csv(CHECKS))
        else:
            assert not (HERE / "seal.json").exists()
            save_table(t, "age_inputs", HERE)
        print("Age-adjusted leads", t["values"].sum(), sha(CHECKS))
    else:
        verify()
