"""Derive age sensitivity and timing placebo from the unchanged archive."""

from pathlib import Path
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd

from ages import (
    HERE,
    Y,
    LEADS,
    AGES,
    RULES,
    OFFSET,
    starting_curve,
    responses,
    observed,
    collapse,
    retained,
    metrics,
    donor,
    paired,
)

sys.path[:0] = [str(HERE.parent / "calendar_changes"), str(Y)]
from reconcile import (
    bindings,
    verify,
    COHORTS,
    YEARS,
    WORK,
    integrity,
    build,
    paths,
    checksum,
    save,
    write,
    load,
    digest,
    sha,
)
from intervals import blocks, REPS
from resampling import station_stat

DEST = HERE / "evidence"
X = Y.parent / "20261225_transfer90"
OLD = X / "age_inputs.csv"
OLD_SCORES = X / "evidence/age_years.csv"
CACHE = WORK / "age_replication"
CACHE.mkdir(exist_ok=True, parents=True)


def sources():
    info = bindings()
    for f in [
        HERE / "design.json",
        HERE / "ages.py",
        HERE / "age_replay.py",
        OLD,
        OLD_SCORES,
        HERE.parent / "calendar_changes" / "evidence" / "ledger.json",
        X / "intervals.py",
        Y.parent / "20261224_horizon90" / "resampling.py",
    ]:
        info[f.relative_to(Y.parent).as_posix()] = sha(f)
    return info


def estimate(w, mask, loss):
    # Columns of the time-by-station matrix are kept paired by common starts.
    n, s, k = mask.shape
    assert loss.shape[:3] == mask.shape and len(w) == REPS
    a = loss.shape[3]
    assert mask.any(axis=(0, 1)).all()
    num = np.where(mask[..., None], loss, 0.0).reshape(n, -1)
    den = mask.reshape(n, -1).astype(float)
    results = []
    for i in range(0, len(w), 224):
        weights = w[i : i + 224].astype(float)
        v = (weights @ num).reshape(-1, s, k, a)
        count = (weights @ den).reshape(-1, s, k, 1)
        x = np.divide(v, count, out=np.full_like(v, np.nan), where=count > 0)
        results.append(np.nanmean(np.sqrt(x), axis=1))
    d = np.concatenate(results, axis=0)
    assert np.isfinite(d).all()
    examples = np.array([0, 12, 31, 1000, REPS - 1])
    for j in range(len(AGES)):
        q = station_stat(loss[..., j], mask, w[examples])
        np.testing.assert_allclose(q, d[examples, :, j], atol=1.0e-9, rtol=0)
    return d


def check_transfer(s, a, stat, year, reg):
    panel = reg + "_target"
    frame = pd.read_csv(OLD).query("year==@year and panel==@panel")
    for row in frame.itertuples():
        p = s.copy()
        p[..., :7] += a[..., AGES.index(row.delay)]
        assert checksum(p) == row.sha256
    ref = pd.read_csv(OLD_SCORES).query("year==@year and panel==@panel and law=='age'")
    t = stat[stat.support == "standard"].merge(
        ref, on=["delay", "endpoint"], validate="one_to_one", suffixes=("", "_old")
    )
    assert len(t) == 11
    for k in ["sites", "records", "rmse"]:
        np.testing.assert_allclose(t[k], t[k + "_old"], atol=1e-7, rtol=0)
    return dict(
        trajectories=len(frame),
        scores=len(t),
        max_mm=float(max(abs(t.rmse - t.rmse_old))),
    )


def case(job):
    g, r, key = job
    assert key == sources()
    out = CACHE / (g + "_" + r)
    out.mkdir(exist_ok=True)
    log = out / "run.json"
    if log.exists():
        v = load(log)
        assert v["input"] == key and all(
            digest(out / f) == c for f, c in v["files"].items()
        )
        return v
    old = integrity().set_index(["study", "region", "year"])
    all_levels = []
    all_changes = []
    swaps = []
    swapped = []
    annual = {}
    checks = []
    draws = []
    row_digests = []
    for y in YEARS:
        item = old.loc[g, r, y]
        obj = build(g, r, y)
        x = paths(obj.case, g)
        assert sha(obj.case.path / "info.npz") == item["info"]
        assert all(checksum(p) == item[k] for k, p in x.items())
        s = starting_curve(x)
        # Restrict every trajectory before viewing observations at these starts.
        errors = {k: responses(x, k) for k in RULES}
        obs, valid = observed(obj.yday, obj.nobs)
        t = dict(year=y, names=obj.names, y=obs, valid=valid, **errors)
        annual[y] = t
        w = blocks(y, len(s))
        by = []
        for k in RULES:
            a = t[k]
            z, shift, n = collapse(obs - s, valid, a)
            status = metrics(z, shift, n, AGES)
            if g == "transfer" and k == "short":
                checks.append(check_transfer(s, a, status, y, r))
            loss = (z[..., None] - shift) ** 2
            d = estimate(w, retained(n, "standard"), loss)
            assert np.array_equal(d[:, :, 7], d[:, :, -1])
            by.append(d)
            row_digests.append(
                dict(
                    year=y,
                    model=k,
                    base=checksum(s),
                    corrections=checksum(a),
                    draws=digest_matrix(w),
                    n=len(s),
                    sites=s.shape[1],
                )
            )
            all_levels.append(status.assign(model=k, year=y))
            if y > 2017:
                v, record = donor(annual[y - 1], t, s, k)
                swaps.append(v)
                swapped.append(record)
        draws.append(np.stack(by, axis=1))
    for a, b in combinations(YEARS, 2):
        for k in RULES:
            all_changes.append(paired(annual[a], annual[b], k))
    files = {}
    for name, frames in [
        ("annual", all_levels),
        ("earlier", swaps),
        ("contrasts", all_changes),
        ("support", [pd.DataFrame(swapped)]),
        ("paths", [pd.DataFrame(row_digests)]),
    ]:
        z = pd.concat(frames, ignore_index=True).assign(study=g, region=r)
        files[name + ".csv.gz"] = save(z, out / (name + ".csv.gz"))
    d = np.stack(draws)
    assert d.shape == (9, REPS, 2, 4, len(AGES))
    np.save(out / "draws.npy", d)
    files["draws.npy"] = digest(out / "draws.npy")
    details = dict(
        input=key, files=files, scores=checks, study=g, region=r, shape=list(d.shape)
    )
    write(log, details)
    print(g, r, d.shape, len(checks), flush=True)
    return details


def digest_matrix(w):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(w, dtype="<i2")).hexdigest()


def available():
    s = sources()
    records = {}
    for g, r in COHORTS:
        d = CACHE / (g + "_" + r)
        v = load(d / "run.json")
        assert v["input"] == s
        assert all(digest(d / f) == x for f, x in v["files"].items())
        records[g + "_" + r] = {k: q for k, q in v.items() if k != "input"}
    return s, records


def read(name):
    return pd.concat(
        [
            pd.read_csv(
                CACHE / (g + "_" + r) / (name + ".csv.gz"), float_precision="round_trip"
            )
            for g, r in COHORTS
        ],
        ignore_index=True,
    )


def publish():
    key, rec = available()
    DEST.mkdir(exist_ok=True, parents=True)
    data = {}
    for k in ["annual", "earlier", "contrasts", "support", "paths"]:
        t = read(k)
        suffix = ".csv.gz" if k == "contrasts" else ".csv"
        data[k + suffix] = save(t, DEST / (k + suffix))
    print(write(DEST / "ledger.json", dict(sources=key, records=rec, tables=data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "all", "publish"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    s = sources()
    if a.action == "check":
        print(case((*COHORTS[0], s))["scores"])
    if a.action == "all":
        with ProcessPoolExecutor(a.workers) as pool:
            receipts = list(pool.map(case, [(g, r, s) for g, r in COHORTS]))
        publish()
    if a.action == "publish":
        publish()
