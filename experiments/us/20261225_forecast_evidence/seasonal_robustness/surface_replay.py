"""Recover matched seasonal controls. This module never requests target observations."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Z = HERE.parent
sys.path.insert(0, str(Z))
from catalog import A, O, H, X, C, J, Y, BASE, digest, load, write, table

sys.path[:0] = [str(Y), str(C), str(X), str(H)]
from networks import frame, COHORTS, YEARS, n_days, checksum
from spec import Case
from annual_surface import build, CALENDARS
from choose_calendar import read
from reference_update import combine
from compare import windows
from state import source, calendar
from observations import references as transfer
from calendar_inputs import references as other
from pacific_inputs import regional
from freeze import require_seal
from daily import timeidx

OLDER = ("western", "west")
SAMPLES = (OLDER, *COHORTS)
BASES = ("H", "S", "T", "M")
NAMED = dict(H="harmonic", S="season", T="twelve", M="calendar")
CACHE = O / "seasonal_robustness"
OUTPUT = HERE / "evidence"
MESSAGE = OUTPUT / "surfaces.json"
ARCHIVE = H / "frozen_outputs.csv"


def years(key):
    return tuple(range(2022, 2026)) if key == OLDER else YEARS


def evidence():
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    required = [
        HERE / "surface_replay.py",
        HERE / "design.json",
        ARCHIVE,
        H / "seal.json",
        H / "release_receipt.json",
        C / "decision.json",
        C / "annual_surface.py",
        C / "reference_update.py",
        C / "choose_calendar.py",
        C / "calendar_inputs.py",
        J / "pacific_inputs.py",
        X / "observations.py",
        Y / "networks.py",
        Y / "binding.json",
        H / "state.py",
        H / "cycle_control.py",
        H / "background.py",
        H / "separation.py",
        H / "spec.py",
    ]
    m = load(H / "seal.json")
    assert m["sha256"][ARCHIVE.relative_to(BASE).as_posix()] == digest(ARCHIVE)
    return {q.relative_to(BASE).as_posix(): digest(q) for q in required}


def network(key, year):
    g, r = key
    t = timeidx(str(year) + "-01-01")
    if key == OLDER:
        c = Case("original", year)
        ref, z, _ = source("ngl", c.key, year)
        z = z[:t]
        o = calendar(year, c.full)
    else:
        c = frame(g, r, year)
        o = c.orig
        if g == "transfer":
            ref, z, _ = transfer(r, str(year) + "-01-01")
        elif g == "calendar":
            ref, z, _ = other(r, t)
        else:
            assert g == "pacific"
            ref, z, _ = regional(r, t)
    query = c.query()
    assert z.shape == (t, len(ref)) and t == o[0]
    assert set(ref.station).isdisjoint(query.station)
    return c, ref, z, query, o


def check_files(c, key):
    if key == OLDER:
        sig = pd.read_csv(ARCHIVE).set_index("relative").sha256
        base = c.path.resolve().relative_to(A)
        return {
            name: sig[(base / (name + ".npy")).as_posix()]
            for name in ["season", "twelve", "harmonic", "split"]
        }
    if key[0] == "transfer":
        meta = load(c.path / "core.json")
    else:
        meta = c.manifest()
    want = (
        set(NAMED.values())
        if key[0] == "calendar"
        else (
            {"season", "twelve", "calendar"}
            if key[0] == "pacific"
            else {"season", "twelve", "harmonic"}
        )
    )
    return {n: meta["arrays"][n + ".npy"]["sha256"] for n in want}


def fold_path(key, y):
    return CACHE / ("_".join([*key, str(y)]))


def job(item):
    key, y, proof = item
    dest = fold_path(key, y)
    f = dest / "fixed.npz"
    done = dest / "surfaces.json"
    if done.exists():
        d = load(done)
        assert proof == d["proof"] and digest(f) == d["digest"]
        return d
    c, ref, z, query, o = network(key, y)
    surface = build(z, ref, query, o, len(z))
    approx = dict(
        H=surface.choices["harmonic"],
        S=surface.choices["season"],
        T=surface.choices["twelve"],
        M=combine(surface, read()["calendar"]),
    )
    expect = check_files(c, key)
    n = n_days(y)
    observations = []
    keep = {}
    for b in BASES:
        k = NAMED[b]
        native = k in expect
        computed = windows(approx[b])[:n]
        predicted = computed
        error = None
        if native:
            assert digest(c.path / (k + ".npy")) == expect[k]
            predicted = c.read(k)[:n]
            assert predicted.shape == computed.shape
            error = float(np.max(abs(predicted - computed)))
            assert error < 3.0e-4, (key, y, k, error)
        assert np.all(np.isfinite(predicted)) and np.all(predicted >= 0.0)
        assert np.array_equal(predicted[:-1, :, 1:], predicted[1:, :, :-1])
        sheet = np.concatenate([predicted[:, :, 0], predicted[-1, :, 1:].T])
        check = np.lib.stride_tricks.sliding_window_view(sheet, 90, axis=0)
        assert np.array_equal(check, predicted)
        keep[b] = sheet
        observations.append(
            dict(
                study=key[0],
                region=key[1],
                year=y,
                background=b,
                sites=len(query),
                starts=n,
                prior_references=int(surface.ok.sum()),
                native=native,
                maximum_mm=error,
                computed=checksum(computed),
                accepted=checksum(predicted),
            )
        )
    assert len(keep) == 4 and n == len(keep["S"]) - 89
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(f, names=query.station.to_numpy(dtype=str), **keep)
    d = dict(
        proof=proof,
        digest=digest(f),
        audit=observations,
        year=y,
        region=key[1],
        study=key[0],
        prior_digest=checksum(z),
        names=ref.station.to_list(),
    )
    write(done, d)
    print(
        key,
        y,
        len(query),
        max(r["maximum_mm"] for r in observations if r["native"]),
        flush=True,
    )
    return d


def run(workers):
    inputs = evidence()
    assert require_seal() == load(H / "release_receipt.json")["commit"]
    mix = read()["calendar"]
    assert len(mix) == 11 and abs(sum(mix) - 1) < 1.0e-6
    tasks = [(k, y, inputs) for k in SAMPLES for y in years(k)]
    if workers == 1:
        result = [job(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as p:
            result = list(p.map(job, tasks))
    audit = pd.DataFrame([r for d in result for r in d["audit"]])
    assert len(audit) == 412 and len(result) == 103
    refs = {
        fold_path((d["study"], d["region"]), d["year"]).name: [
            d["prior_digest"],
            d["digest"],
        ]
        for d in result
    }
    c = table(OUTPUT / "surfaces.csv", audit)
    d = dict(
        proof=inputs,
        calendar=dict(zip(CALENDARS, mix)),
        max_abs_mm=audit.maximum_mm.max(),
        native=int(audit.native.sum()),
        total=len(audit),
        sources=refs,
        table=c,
    )
    print(d["native"], d["max_abs_mm"], write(MESSAGE, d))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args().workers)
