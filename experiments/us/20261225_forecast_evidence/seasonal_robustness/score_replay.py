"""Paired replay of existing forecasts. Seasonal surfaces have their own provenance."""

from pathlib import Path
import sys
import argparse
import itertools
import hashlib
from concurrent.futures import ProcessPoolExecutor
from surface_replay import (
    HERE,
    Z,
    Y,
    H,
    BASE,
    OUTPUT,
    CACHE,
    MESSAGE,
    OLDER,
    SAMPLES,
    COHORTS,
    fold_path,
    evidence,
    years,
    check_files,
    require_seal,
    Case,
    load,
    write,
    table,
    digest,
    pd,
    np,
    checksum,
)
from paired_means import (
    CAL,
    COLUMNS,
    FIELDS,
    SCORES,
    COMPARISON,
    BANDS,
    annual,
    relative_changes,
    array,
    difference,
)

sys.path[:0] = [str(Z / "calendar_changes"), str(Z / "data_age")]
from reconcile import bindings, build, integrity, paths
from difference import matched
from verification import Panel
from intervals import blocks, REPS
from resampling import station_stat

LEDGER = OUTPUT / "results.json"
PREV = H / "evidence/windows_original_years.csv"
FIRST = Y / "evidence/annual.csv"


def signature():
    info = load(MESSAGE)
    assert info["proof"] == evidence()
    assert info["table"] == digest(OUTPUT / "surfaces.csv")
    assert require_seal() == load(H / "release_receipt.json")["commit"]
    d = bindings()
    for p in [
        MESSAGE,
        HERE / "score_replay.py",
        HERE / "paired_means.py",
        H / "resampling.py",
        Z.parent / "20261225_transfer90/intervals.py",
        PREV,
        FIRST,
    ]:
        d[p.relative_to(Z.parent).as_posix()] = digest(p)
    return d


def boot(valid, loss, year):
    n, m, k = valid.shape
    w = blocks(year, n)
    a = loss.shape[3]
    assert loss.shape == (n, m, k, a)
    x = np.where(valid[..., None], loss, 0.0).reshape(n, -1)
    weight = valid.astype(float).reshape(n, -1)
    rep = []
    for i in range(0, REPS, 120):
        d = w[i : i + 120].astype(float)
        count = (d @ weight).reshape(-1, m, k, 1)
        v = (d @ x).reshape(-1, m, k, a)
        v = np.divide(v, count, out=np.full_like(v, np.nan), where=count > 0)
        rep.append(np.nanmean(np.sqrt(v), axis=1))
    result = np.concatenate(rep)
    assert np.isfinite(result).all()
    pick = [0, 2, 53, 2666, 3998]
    for j in range(a):
        q = station_stat(loss[..., j], valid, w[pick])
        np.testing.assert_allclose(q, result[pick, :, j], rtol=0, atol=1.0e-9)
    return result, hashlib.sha256(w.tobytes()).hexdigest()


def take(key, y, records, files):
    f = fold_path(key, y) / "fixed.npz"
    assert digest(f) == files[f.parent.name][1]
    g, r = key
    if key == OLDER:
        c = Case("original", y)
        assert digest(c.path / "split.npy") == check_files(c, key)["split"]
        p = Panel(c)
        original = c.read("split")[: p.n]
        season = c.read("season")[: p.n]
    else:
        p = build(g, r, y)
        a = paths(p.case, g)
        item = records.loc[g, r, y]
        assert digest(p.case.path / "info.npz") == item["info"]
        assert all(checksum(v) == item[m] for m, v in a.items())
        original = a["short"]
        season = a["season"]
    with np.load(f) as s:
        names = s["names"].copy()
        assert np.array_equal(p.names, names)
        values = {
            k: np.lib.stride_tricks.sliding_window_view(s[k], 90, axis=0) for k in CAL
        }
    assert np.array_equal(season, values["S"])
    if key != OLDER:
        assert np.array_equal(original[..., 7:], season[..., 7:])
    assert p.yday.shape == original.shape == season.shape
    return dict(
        names=names, nobs=p.nobs, values=dict(values, original=original, obs=p.yday)
    )


def use_old(key, x):
    g, r = key
    if key == OLDER:
        d = pd.read_csv(PREV)
        d = d.query("period=='main' and mode=='standard' and region=='original'")
        names = dict(original="split", H="harmonic", S="season", T="twelve")
    else:
        d = pd.read_csv(FIRST).query("study==@g and region==@r")
        names = dict(original="short", S="season", week_S="short")
    t = x.loc[x.support.eq("standard") & x.model.isin(list(names))].copy()
    t["ref"] = t.model.map(names)
    p = t.merge(
        d.rename(columns={"model": "ref"}),
        on=["year", "ref", "endpoint"],
        how="inner",
        suffixes=("", "_old"),
        validate="many_to_one",
    )
    assert len(p) == len(t) == len(years(key)) * len(names) * 2
    for k in [*FIELDS, "sites", "records"]:
        np.testing.assert_allclose(p[k], p[k + "_old"], rtol=0.0, atol=1.0e-6)
    return len(t), float(np.max(abs(p.rmse - p.rmse_old)))


def run_case(task):
    key, inputs = task
    assert signature() == inputs
    g, r = key
    out = CACHE / ("scores_" + g + "_" + r)
    done = out / "receipt.json"
    if done.is_file():
        d = load(done)
        assert d["inputs"] == inputs and all(
            digest(out / k) == v for k, v in d["files"].items()
        )
        return d
    data = integrity().set_index(["study", "region", "year"])
    files = load(MESSAGE)["sources"]
    points = []
    ss = {}
    dists = []
    trace = []
    for y in years(key):
        a = take(key, y, data, files)
        ss[y] = a
        p, valid, loss = annual(a["values"], a["nobs"])
        p = pd.DataFrame(p).assign(study=g, region=r, year=y)
        points.append(p)
        rep, h = boot(valid, loss, y)
        if key != OLDER:
            np.testing.assert_allclose(
                rep[..., COLUMNS.index("week_S")],
                rep[..., COLUMNS.index("original")],
                rtol=0,
                atol=1.0e-9,
            )
        dists.append(rep)
        trace.append(
            dict(
                year=y,
                draws=h,
                input=checksum(a["values"]["original"]),
                observation=checksum(a["values"]["obs"]),
            )
        )
    scores = pd.concat(points, ignore_index=True)
    n, diff = use_old(key, scores)
    all_pairs = []
    for a, b in itertools.combinations(years(key), 2):
        assert np.array_equal(ss[a]["names"], ss[b]["names"])
        q = relative_changes(ss[a], ss[b], *matched(a, b))
        all_pairs.append(pd.DataFrame(q).assign(study=g, region=r, a=a, b=b))
    out.mkdir(parents=True, exist_ok=True)
    p = out / "draws.npy"
    np.save(p, np.stack(dists))
    checks = {"draws.npy": digest(p)}
    # Local values retain full precision for regional averages.
    for filename, df in [
        ("annual.csv", scores),
        ("pairs.csv", pd.concat(all_pairs, ignore_index=True)),
    ]:
        f = out / filename
        df.to_csv(f, index=False, lineterminator="\n")
        checks[filename] = digest(f)
    receipt = dict(
        study=g,
        region=r,
        inputs=inputs,
        rows=n,
        maximum_mm=diff,
        files=checks,
        trace=trace,
    )
    write(done, receipt)
    print(key, n, diff, flush=True)
    return receipt


def run(workers):
    sign = signature()
    jobs = [(k, sign) for k in SAMPLES]
    if workers == 1:
        result = [run_case(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            result = list(pool.map(run_case, jobs))
    files = {}
    audits = []
    for result0 in result:
        g, r = result0["study"], result0["region"]
        t = CACHE / ("scores_" + g + "_" + r)
        files[t.name] = digest(t / "receipt.json")
        for row in result0["trace"]:
            audits.append(dict(study=g, region=r, **row))
    t = pd.DataFrame(audits)
    assert t.groupby("year").draws.nunique().eq(1).all()
    item = dict(
        inputs=sign,
        receipts=files,
        trace=table(OUTPUT / "checks.csv", t),
        replicates=REPS,
        repeated=sum(x["rows"] for x in result),
        maximum_mm=max(x["maximum_mm"] for x in result),
    )
    print(write(LEDGER, item), item["repeated"], item["maximum_mm"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=2)
    run(cli.parse_args().workers)
