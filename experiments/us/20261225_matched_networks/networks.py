"""A common within-year experiment from three frozen prediction archives."""

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
X = HERE.parent / "20261225_transfer90"
C = HERE.parent / "20261225_calendar90"
J = HERE.parent / "20261225_pacific90"
W = HERE.parent / "20261225_window_skill"
sys.path[:0] = [str(J), str(C), str(X), str(W)]
from transfer_setup import YEARS, REGIONS as PRIOR
from archive_design import DOMAINS, geo_km, RAW, sha, dump
from pacific_frame import REGIONS
from casework import Frame
from issue_set import Trial
from pacific_issue import Case
from verification import save_table
from freeze import git

REPO = HERE.parents[2]
STUDIES = {"transfer": (X, PRIOR), "calendar": (C, DOMAINS), "pacific": (J, REGIONS)}
COHORTS = tuple((k, r) for k, (_, rr) in STUDIES.items() for r in rr)
AREAS = tuple(dict.fromkeys(r for k, r in COHORTS))
CONTROL = ("season", "persistence", "split", "gru")
ALL = (*CONTROL, "short", "week_west")
RESULT = HERE / "evidence"
SEAL = HERE / "binding.json"
WORK = RAW / "network_comparison"


def frame(source, region, year):
    assert (source, region) in COHORTS and year in YEARS
    if source == "transfer":
        return Frame(region, "target", year)
    if source == "calendar":
        return Trial(region, year)
    return Case(region, year)


def metadata():
    combined = []
    for key, (p, regions) in STUDIES.items():
        f = pd.read_csv(p / "sites.csv", dtype={"station": str})
        d = f[f.role == "target"][["station", "lat", "lon", "height", "region"]].assign(
            study=key
        )
        assert set(d.region) == set(regions)
        for reg in regions:
            assert set(d.loc[d.region == reg, "station"]) == set(
                frame(key, reg, 2017).query().station
            )
        combined.append(d)
    allsites = pd.concat(combined, ignore_index=True)
    assert len(allsites) == allsites.station.nunique() == 608
    coords = geo_km(allsites)
    near = cKDTree(coords).query(coords, k=2)[0][:, 1]
    assert min(near) > 5.0
    allsites["nearest_km"] = near
    return allsites


def checksum(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4")).hexdigest()


def n_days(year):
    return (
        pd.Timestamp(year=year + 1, month=1, day=1)
        - pd.Timestamp(year=year, month=1, day=1)
    ).days - 90


def paths(c, source):
    """Restrict Pacific starts, retaining its origin-specific 90 daily forecasts."""
    n = n_days(c.year)
    assert len(c.orig) == n + (90 if source == "pacific" else 0)
    d = {k: c.read(k)[:n] for k in CONTROL}
    short = c.read("early" if source == "pacific" else "project_early")[:n]
    for k, values in (("short", short), ("week_west", d["split"])):
        t = d["season"].copy()
        t[..., :7] = values[..., :7]
        d[k] = t
        assert np.array_equal(t[..., 7:], d["season"][..., 7:])
    if source != "pacific":
        assert np.array_equal(short, d["short"])
    if source == "transfer":
        assert np.array_equal(c.read("near_location"), short[..., :7])
    assert all(
        a.shape == (n, len(c.query()), 90) and np.isfinite(a).all() for a in d.values()
    )
    return d


def record(key, region, y):
    c = frame(key, region, y)
    if key == "transfer":
        docs = [
            json.loads((c.path / (k + ".json")).read_bytes())
            for k in ("core", "response")
        ]
    else:
        docs = [c.manifest()]
    declared = {k: v["sha256"] for d in docs for k, v in d["arrays"].items()}
    need = [*CONTROL, "early" if key == "pacific" else "project_early"]
    if key == "transfer":
        need.append("near_location")
    for k in need:
        f = c.path / (k + ".npy")
        assert declared[f.name] == sha(f)
    data = paths(c, key)
    return dict(
        study=key,
        region=region,
        year=y,
        sites=len(c.query()),
        starts=n_days(y),
        info=sha(c.path / "info.npz"),
        **{k: checksum(v) for k, v in data.items()},
    )


def prior_locks(group):
    from pacific_lock import untouched
    from release_calendar import require_release
    from embargo import require_release as first

    first()
    require_release()
    untouched()
    if group == "pacific":
        assert (J / "seal.json").is_file()


def inventory(group):
    prior_locks(group)
    result = []
    for tag, reg in COHORTS:
        if tag != group:
            continue
        for year in YEARS:
            result.append(record(group, reg, year))
        print("bound", tag, reg, len(result), flush=True)
    prior_locks(group)
    file = HERE / (group + ".csv")
    raw = pd.DataFrame(result).to_csv(index=False, lineterminator="\n").encode()
    if file.exists():
        assert file.read_bytes() == raw
    else:
        file.write_bytes(raw)


def sources():
    files = [
        HERE / v
        for v in (
            "analysis.json",
            "networks.py",
            "joint.py",
            "synthesis.py",
            "test_joint.py",
            "matched_sites.csv",
        )
    ]
    for group, (p, _) in STUDIES.items():
        files.extend([HERE / (group + ".csv"), p / "seal.json"])
    files.append(W / "rooted.py")
    return {v.relative_to(REPO).as_posix(): sha(v) for v in files}


def integrity():
    d = pd.concat(
        [pd.read_csv(HERE / (k + ".csv")) for k in STUDIES], ignore_index=True
    )
    assert (
        len(d) == len(COHORTS) * len(YEARS) == 99
        and not d.duplicated(["study", "region", "year"]).any()
    )
    assert (d.groupby("year").sites.sum() == 608).all()
    for r in d.itertuples():
        assert n_days(r.year) == r.starts
    return d


def bind():
    assert not SEAL.exists()
    for group in STUDIES:
        inventory(group)
    z = integrity()
    p = save_table(metadata(), "matched_sites", HERE)
    inputs = sources()
    prior_locks("pacific")
    dump(
        dict(
            utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            sources=inputs,
            cases=len(z),
            target_sites=len(pd.read_csv(p)),
            values=int((z.sites * z.starts).sum()) * len(ALL) * 90,
            format="SHA-256 of contiguous row-major little-endian float32 arrays after origin alignment",
        ),
        SEAL,
    )
    print(sha(SEAL))


def locked(remote=False):
    doc = json.loads(SEAL.read_bytes())
    assert doc["sources"] == sources() and len(integrity()) == doc["cases"]
    if remote:
        prior_locks("pacific")
        branch = git("branch", "--show-current")
        head = git("rev-parse", "HEAD")
        assert git("ls-remote", "origin", "refs/heads/" + branch).split()[0] == head
        for v in [*doc["sources"], SEAL.relative_to(REPO).as_posix()]:
            assert git("hash-object", v) == git("rev-parse", "HEAD:" + v)
    return sha(SEAL)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=(*STUDIES, "bind", "public"))
    a = p.parse_args()
    if a.step == "public":
        print(locked(True))
    elif a.step == "bind":
        bind()
    else:
        inventory(a.step)
