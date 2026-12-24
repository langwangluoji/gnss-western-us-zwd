"""Bind compact daily forecast updates to their parent archives ahead of verification."""

import argparse
import datetime as dt
import json
import os
import numpy as np
import pandas as pd
from projection_history import (
    HERE,
    C,
    J,
    HIST,
    GROUPS,
    START,
    settings,
    identity,
    read_history,
    sha,
    dump,
)
from projection import (
    METHODS,
    BANDS,
    earlier_scores,
    calibrate,
    features,
    updates,
    path,
)
from verification import save_table
from freeze import git

REPO = HERE.parents[2]
PARENTS = {"calendar": C, "pacific": J}
CHANNELS = (*METHODS, "early")


def check_closed(study):
    if study == "calendar":
        from release_calendar import unseen

        unseen()
    else:
        from pacific_lock import untouched

        untouched()
    assert not (PARENTS[study] / "release_receipt.json").exists()


def dest(group):
    return HERE / group / "projection"


def output(c):
    return HIST / "issued" / f"{c.region}_{c.year}.npz"


def case(reg, y):
    if reg in GROUPS["calendar"]:
        from issue_set import Trial

        return Trial(reg, y)
    from pacific_issue import Case

    return Case(reg, y)


def get_history(reg, upper):
    src = identity(reg)
    store = {}
    summary = []
    for y in range(START, upper):
        d, f = read_history(reg, y, src)
        if f is None:
            assert not store
        else:
            if store:
                for key in ("names", "ref", "fold"):
                    np.testing.assert_array_equal(store[y - 1][key], f[key])
            store[y] = f
        summary.append({k: v for k, v in d.items() if k != "sources"})
    return store, summary


def components(c):
    ar = c.manifest()["arrays"]
    for name in ("early", "calendar"):
        p = c.path / (name + ".npy")
        assert ar[p.name]["sha256"] == sha(p)
    early = c.read("early")
    cal = c.read("calendar")
    assert np.array_equal(early[..., 7:], cal[..., 7:])
    a = early[..., :7].astype(float).mean(-1) - cal[..., :7].astype(float).mean(-1)
    assert np.isfinite(a).all()
    return early, a


def issue(c, history):
    assert max(history) < c.year
    for d in history.values():
        assert d["days"][-1] < c.orig[0]
        assert np.array_equal(d["names"], c.query().station.values)
    beta, report = calibrate(earlier_scores(history, c.year), c.year)
    early, a = components(c)
    signal = features(history, c.year, c.orig, a, "query")
    upd = updates(signal, beta)
    f = output(c)
    f.parent.mkdir(parents=True, exist_ok=True)
    data = dict(update=upd, signal=np.stack([signal[k] for k in METHODS], -1))
    if f.exists():
        with np.load(f) as d:
            for k, v in data.items():
                np.testing.assert_array_equal(d[k], v)
    else:
        t = f.with_suffix(".partial.npz")
        np.savez(t, **data)
        os.replace(t, f)
    prefix = []
    for idx in [0, 59, len(a) // 2, len(a) - 1]:
        state = features(
            history, c.year, c.orig[idx : idx + 1], a[idx : idx + 1], "query"
        )
        delta = updates(state, beta)
        for name in METHODS:
            pred = path(early[idx : idx + 1], delta, name)
            expected = path(early[idx : idx + 1], upd[idx : idx + 1], name)
            prefix.append(
                dict(
                    issue=idx,
                    model=name,
                    max_mm=float(np.max(np.abs(pred - expected))),
                    values=pred.size,
                )
            )
    desc = []
    for k, name in enumerate(METHODS):
        for j, (lo, hi) in enumerate(BANDS):
            before = early[..., lo - 1 : hi].astype(float) + upd[..., j, k, None]
            desc.append(
                dict(
                    first=lo,
                    last=hi,
                    model=name,
                    negative=int((before < 0).sum()),
                    values=before.size,
                    rms=float(np.mean(upd[..., j, k] ** 2) ** 0.5),
                )
            )
    info = dict(
        file=f.name,
        sha256=sha(f),
        through=max(history),
        start=int(c.orig[0]),
        last=int(c.orig[-1]),
        parent_forecast=sha(c.path / "early.npy"),
        parent_calendar=sha(c.path / "calendar.npy"),
    )
    return [
        pd.DataFrame(v).assign(region=c.region, year=c.year)
        for v in (report, prefix, desc, [info])
    ]


def audit_calibration_frames():
    total = 0
    for reg in GROUPS["calendar"]:
        for y in range(START, settings(reg)[1]):
            a = HIST / "history" / f"{reg}_{y}.npz"
            b = HIST / "grouped" / a.name
            if not a.is_file():
                return None
            with np.load(a) as f, np.load(b) as g:
                assert f.files == g.files
                for k in f.files:
                    np.testing.assert_array_equal(f[k], g[k])
            total += 1
    return total


def generate(group):
    check_closed(group)
    assert not (dest(group) / "lock.json").exists()
    ids = []
    cases = []
    for reg in GROUPS[group]:
        history, summary = get_history(reg, settings(reg)[1])
        ids.extend(summary)
        for y in range(2017, settings(reg)[1] + 1):
            c = case(reg, y)
            prior = {i: d for i, d in history.items() if i < y}
            r = issue(c, prior)
            if y in history:
                _, a = components(c)
                old = history[y]["query"][: len(a)]
                dev = float(np.max(np.abs(a - old)))
                assert dev < 0.005, (reg, y, dev)
                r[-1]["history_replay_max_mm"] = dev
            cases.append(r)
        print("bound", reg, len(cases), flush=True)
    if group == "calendar":
        print("comparison to first pass where available", audit_calibration_frames())
    check_closed(group)
    save_table(pd.DataFrame(ids), "histories", dest(group))
    for field, pieces in zip(
        ("coefficients", "prefix", "clipping", "issued"), zip(*cases), strict=True
    ):
        save_table(pd.concat(pieces, ignore_index=True), field, dest(group))


def read(p):
    return json.loads(p.read_bytes())


def summary(group):
    folder = dest(group)
    files = pd.read_csv(folder / "issued.csv")
    c = pd.read_csv(folder / "coefficients.csv")
    q = pd.read_csv(folder / "prefix.csv")
    bank = pd.read_csv(folder / "histories.csv")
    assert len(files) == (40 if group == "calendar" else 36)
    assert len(c) == 6 * len(files) and (c.max_year < c.year).all()
    assert (files.through == files.year - 1).all() and len(q) == 16 * len(files)
    assert np.isfinite(q.max_mm).all() and max(q.max_mm) < 1e-5
    assert set(files.region) == set(GROUPS[group])
    for reg in GROUPS[group]:
        old, rows = get_history(reg, settings(reg)[1])
        for row in rows:
            sub = bank[(bank.region == reg) & (bank.year == row["year"])]
            assert len(sub) == 1 and bool(sub.skip.iloc[0]) == row["skip"]
            if not row["skip"]:
                assert sub.sha256.iloc[0] == row["sha256"]
    for r in files.itertuples():
        f = case(r.region, r.year)
        assert r.file == output(f).name and sha(output(f)) == r.sha256
        assert (
            sha(f.path / "early.npy") == r.parent_forecast
            and sha(f.path / "calendar.npy") == r.parent_calendar
        )
    return dict(
        files=len(files),
        histories=len(bank),
        trajectory_values=int(q["values"].sum()),
        max_mm=float(q.max_mm.max()),
        replay_max_mm=float(files.history_replay_max_mm.max()),
    )


def sources(group):
    inputs = [PARENTS[group] / "seal.json"]
    names = [
        "projection_plan.json",
        "fold_note.json",
        "projection.py",
        "projection_history.py",
        "projection_issue.py",
        "projection_verify.py",
        "test_projection.py",
        "recount.py",
        "assess_windows.py",
        "design.json",
        "rooted.py",
        "test_rooted.py",
    ]
    inputs.extend(HERE / s for s in names)
    inputs.extend(
        dest(group) / (n + ".csv")
        for n in ("histories", "coefficients", "prefix", "clipping", "issued")
    )
    return {f.relative_to(REPO).as_posix(): sha(f) for f in inputs}


def bind(group):
    check_closed(group)
    f = dest(group) / "lock.json"
    assert not f.exists()
    v = summary(group)
    m = sources(group)
    check_closed(group)
    dump(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), files=m, checks=v), f)
    print(group, v, sha(f))


def audit(group, remote=False):
    f = dest(group) / "lock.json"
    m = read(f)
    assert m["files"] == sources(group) and m["checks"] == summary(group)
    if remote:
        check_closed(group)
        b = git("branch", "--show-current")
        head = git("rev-parse", "HEAD")
        assert git("ls-remote", "origin", "refs/heads/" + b).split()[0] == head
        paths = [*m["files"], f.relative_to(REPO).as_posix()]
        for p in paths:
            assert git("hash-object", p) == git("rev-parse", "HEAD:" + p)
    print("fixed", group, m["checks"], flush=True)


def archived(c):
    k = settings(c.region)[0]
    r = pd.read_csv(dest(k) / "issued.csv")
    line = r[(r.year == c.year) & (r.region == c.region)].iloc[0]
    assert sha(output(c)) == line.sha256
    with np.load(output(c)) as f:
        return dict(f)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks must be enabled.")
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=GROUPS)
    p.add_argument("step", choices=("generate", "bind", "require_public", "audit"))
    a = p.parse_args()
    if a.step == "generate":
        generate(a.group)
    elif a.step == "bind":
        bind(a.group)
    else:
        audit(a.group, a.step == "require_public")
