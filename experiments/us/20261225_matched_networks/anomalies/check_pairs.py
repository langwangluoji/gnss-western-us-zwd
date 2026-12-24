"""Secondary interannual contrasts on the locked nine-region predictions."""

import argparse
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from difference import KEYS, MODELS, PAIR, analyze, average, pool, ratios, summaries

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from networks import (
    COHORTS,
    REPO,
    SEAL,
    WORK,
    YEARS,
    checksum,
    dump,
    git,
    integrity,
    locked,
    paths,
    sha,
)
from pacific_lock import untouched
from synthesis import build, previous, released, require_release

FOLDER = WORK / "anomalies"
OUT = HERE / "evidence"
BINDING = HERE / "inputs.json"
SOURCES = ["design.json", "difference.py", "check_pairs.py", "test_difference.py"]


def doc():
    return dict(
        prespecified_checks={f: sha(HERE / f) for f in SOURCES},
        network_binding=locked(False),
    )


def bind():
    untouched()
    assert not BINDING.exists() and not OUT.exists()
    dump(doc(), BINDING)


def verify(remote=False):
    if not __debug__:
        raise RuntimeError("Requires integrity checks.")
    assert doc() == json.loads(BINDING.read_bytes())
    if remote:
        untouched()
        assert not OUT.exists()
        for f in [*(HERE / q for q in SOURCES), BINDING, SEAL]:
            p = f.relative_to(REPO).as_posix()
            assert git("hash-object", p) == git("rev-parse", "HEAD:" + p)
        head = git("rev-parse", "HEAD")
        assert (
            git(
                "ls-remote", "origin", "refs/heads/" + git("branch", "--show-current")
            ).split()[0]
            == head
        )
        print("public binding", head, sha(BINDING))
    else:
        previous()
        require_release()
        released()
    return sha(BINDING)


def compute(args):
    g, reg, binding = args
    assert verify() == binding
    d = FOLDER / f"{g}_{reg}.csv.gz"
    log = d.with_suffix(".json")
    if log.exists():
        meta = json.loads(log.read_bytes())
        assert meta["binding"] == binding and meta["digest"] == sha(d)
        return meta
    rows = integrity().set_index(["study", "region", "year"])
    annual = {}
    for y in YEARS:
        item = rows.loc[(g, reg, y)]
        p = build(g, reg, y)
        assert p.n == item.starts and p.m == item.sites
        assert sha(p.case.path / "info.npz") == item["info"]
        z = paths(p.case, g)
        for k in MODELS:
            assert checksum(z[k]) == item[k]
        annual[y] = dict(
            year=y,
            names=p.names.copy(),
            days=p.nobs,
            obs=p.yday,
            **{k: z[k] for k in MODELS},
        )
        assert p.n == len(p.y) - 90
    parts = []
    for a, b in combinations(YEARS, 2):
        v = analyze(annual[a], annual[b])
        parts.append(v)
    t = pd.concat(parts, ignore_index=True).assign(study=g, region=reg)
    assert len(t) == 36 * 4 * 8 * 5 * 2 and not t.duplicated(KEYS + PAIR).any()
    save(t, d)
    info = dict(
        study=g,
        region=reg,
        binding=binding,
        digest=sha(d),
        rows=len(t),
        missing=int((t.sites == 0).sum()),
    )
    dump(info, log)
    print(g, reg, info["missing"], flush=True)
    return info


def save(z, p):
    raw = z.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    if p.name.endswith(".gz"):
        # gzip mtime=0, no original filename, stable OS marker across systems.
        b = gzip.compress(raw, compresslevel=6, mtime=0)
        raw = b[:9] + b"\xff" + b[10:]
    if p.exists():
        assert p.read_bytes() == raw
    else:
        p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def summarize(b, records):
    t = pd.concat(
        [
            pd.read_csv(FOLDER / f"{g}_{r}.csv.gz", float_precision="round_trip")
            for g, r in COHORTS
        ],
        ignore_index=True,
    )
    assert len(t) == len(COHORTS) * 36 * 4 * 8 * 5 * 2
    assert not t.duplicated(KEYS + PAIR + ["study", "region"]).any()
    assert t.sites.ge(0).all()
    assert np.allclose(
        t.gain_sq, 2 * t["product"] - t.displacement_sq, equal_nan=True, atol=1e-6
    )
    short = t.query("model=='short' and endpoint in ['D1-30','D1-90']")
    assert np.allclose(
        short.gain_sq,
        short["first"] + short["next"] + short.late,
        equal_nan=True,
        atol=1e-6,
    )
    OUT.mkdir(exist_ok=True)
    region = []
    exported = {}
    for (k, r), s in t.groupby(["study", "region"]):
        p = OUT / f"pairs_{k}_{r}.csv.gz"
        exported[p.name] = save(s, p)
    for r, s in t.groupby("region"):
        grouped = pool(s, s.study.nunique())
        region.append(average(grouped).assign(region=r))
    regional = pd.concat(region, ignore_index=True)
    exported["regions.csv"] = save(regional, OUT / "regions.csv")
    summaries_all = []
    for k, s in [("pacific", t[t.study == "pacific"]), ("nine_regions", t)]:
        common = pool(s, s[["study", "region"]].drop_duplicates().shape[0])
        a, drop = summaries(common, YEARS)
        summaries_all.append(a.assign(panel=k))
        for tag, g in [("leave", drop), ("annual_pairs", ratios(common))]:
            p = OUT / f"{tag}_{k}.csv.gz"
            exported[p.name] = save(g, p)
    d = pd.concat(summaries_all, ignore_index=True)
    exported["summary.csv"] = save(d, OUT / "summary.csv")
    f = d.query(
        "panel=='nine_regions' and lag in [0,90] and selection=='all' and support=='standard' and model=='short'"
    )
    print(
        f[["lag", "endpoint", "pairs", "cases", "gain_fraction", "vs_zero", "gain_rms"]]
        .round(5)
        .to_string(index=False)
    )
    dump(dict(inputs=b, archives=records, summaries=exported), OUT / "receipt.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("bind", "public", "score"))
    ap.add_argument("--workers", choices=[1, 2, 3, 4], type=int, default=2)
    a = ap.parse_args()
    if a.action == "bind":
        bind()
    elif a.action == "public":
        verify(True)
    else:
        b = verify()
        FOLDER.mkdir(exist_ok=True, parents=True)
        jobs = [(g, r, b) for g, r in COHORTS]
        with ProcessPoolExecutor(a.workers) as executor:
            logs = list(executor.map(compute, jobs))
        summarize(b, logs)
