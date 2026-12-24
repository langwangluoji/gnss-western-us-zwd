"""Closed 90-day paths. All labels in this file denote model names."""

import argparse
from dataclasses import replace
from functools import lru_cache
import numpy as np
import pandas as pd
from stable_design import (
    F,
    REGIONS,
    YEAR,
    CUT,
    ORIG,
    STORE,
    SEALED,
    frame,
    load,
    digest,
    write,
    table,
    is_closed,
)
from recent_series import stream
from crossfit import (
    prepare,
    build,
    combine,
    engines,
    near,
    signals,
    version,
    data,
    year_size,
    ARCHIVE,
    YEARS,
)
from cycle_fit import components, corrected, parameters, PARAMETERS
from change_fit import context, center, current, window, estimate, BANDS, OUT
from forecast import Model
from fit_responses import configure

STORAGE = STORE / "issued"
FORECASTS = F / "files.csv"
AUDIT = F / "prefix.csv"
ORIGINAL = ("split", "gru", "persistence")
BASES = ("S", "T", "M", "R", "B")
EXPERIMENT = ("paired", "ordinary", "lag")
METHODS = (
    *ORIGINAL,
    *BASES,
    "shared",
    "intercept",
    *("short_" + k for k in BASES),
    *EXPERIMENT,
)
TESTS = (0, 31, 59, 121, 183, 243)
assert len(METHODS) == 18 and len(set(METHODS)) == 18


def fingerprint():
    d = dict(version())
    for p in [
        PARAMETERS,
        ARCHIVE,
        OUT,
        *[
            F / k
            for k in (
                "recent_series.py",
                "reference_inputs.json",
                "evaluation.json",
                "cycle_fit.py",
                "change_fit.py",
                "stable_issue.py",
                "reference_sources.csv",
            )
        ],
    ]:
        d[p.name] = digest(p)
    return d


@lru_cache(1)
def legacy():
    configure(42)
    return Model()


@lru_cache(1)
def previous(reg):
    history = {y: data(reg, y, "query") for y in YEARS}
    params = parameters(YEAR)
    sd, w, past, means = context(history, YEAR, params)
    return history[2017], sd, w, past[2025]


def annual(values, reg, y, base):
    params = parameters(YEAR)
    info = dict(values, stations=frame(reg, "target").station.to_numpy("U4"))
    R, v = components(info, y, base)
    shared, k = corrected(R, v, params["shared"]["weights"])
    stabilized, h = corrected(R, v, params["separate"]["weights"])
    intercept, l = corrected(R, v, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    return dict(values, R=R, B=stabilized, shared=shared, intercept=intercept), [
        h,
        k,
        l,
    ]


def early_only(day, first):
    assert (
        day.shape[:2] == first.shape[:2]
        and first.shape[-1] == 7
        and day.shape[-1] == 90
    )
    y = day.astype(np.float32, copy=True)
    y[:, :, :7] = first
    return y


def modify(early, x, sd, coeff):
    v = early.astype(float, copy=True)
    changed = 0
    for key, (a, b) in BANDS.items():
        add = current(x, sd, coeff[key]["coef"])
        v[..., a - 1 : b] += add[..., None]
        changed += int(np.sum(v[..., a - 1 : b] < 0))
    return np.maximum(v, 0.0).astype("f4"), changed


def generate(reg, origins):
    assert (
        reg in REGIONS
        and np.all(np.isin(origins, ORIG))
        and np.all(np.diff(origins) == 1)
    )
    stop = int(origins[-1]) + 1
    ix = origins - CUT
    r, z, h = stream(reg, stop)
    q = frame(reg, "target")
    base, sd, w, old = previous(reg)
    assert np.array_equal(q.station, base["stations"]) and set(q.station).isdisjoint(
        r.station
    )
    net = z, h, r, q, origins, CUT
    assert z.shape[0] == h.shape[0] == stop
    f = prepare(net)
    assert "labels" not in f
    nr, wts = engines()
    early = near(net, f, nr, "cpu")
    full = np.arange(CUT, CUT + year_size(YEAR) - 90)
    s = build(z[:CUT], r, q, full, CUT)
    weather = signals(z, replace(s, orig=origins), q)["adaptive"]
    raw = {"S": s.choices["season"], "T": s.choices["twelve"], "M": combine(s, wts)}
    for key, name in (("S", "season"), ("T", "twelve")):
        np.testing.assert_allclose(
            raw[key][ix[0] : ix[-1] + 91], f[name], atol=0.0005, rtol=0
        )
    cs, clip = annual(raw, reg, YEAR, base)
    paths = {key: window(x)[ix].astype("f4") for key, x in cs.items()}
    for k in BASES:
        paths["short_" + k] = early_only(paths[k], early)
    z7 = (np.mean(early, axis=2, dtype=float) - window(cs["B"])[ix, :, :7].mean(2)) / sd
    x = center(
        np.concatenate([weather.astype(float), z7[..., None]], axis=-1), w, YEAR, ix
    )
    assert year_size(2025) == year_size(YEAR)
    displacement = center(old[ix], w, YEAR, ix)
    fit = estimate()
    for label in EXPERIMENT:
        u = displacement if label == "lag" else x
        beta = fit["paired" if label == "lag" else label]
        paths[label], n = modify(paths["short_B"], u, sd, beta)
        clip.append(n)
    for k, p in legacy().results(f, z, h, r, q, ORIGINAL, 2017):
        paths[k] = p.astype("f4")
    assert set(paths) == set(METHODS)
    shape = (len(origins), len(q), 90)
    for k, p in paths.items():
        assert p.shape == shape and np.isfinite(p).all() and p.min() >= 0, (
            k,
            p.shape,
            p.min(),
        )
    info = dict(
        names=q.station.to_numpy("U4"),
        planned=r.station.to_numpy("U4"),
        refs=f["refs"].astype("U4"),
        origins=origins,
        signal=x,
        scale=sd,
        lagged=displacement,
        clipping=np.asarray(clip),
    )
    return paths, info


def validate(p):
    for k in BASES:
        assert np.array_equal(p["short_" + k][..., 7:], p[k][..., 7:])
        assert np.array_equal(p["short_" + k][..., :7], p["short_B"][..., :7])
    for k in EXPERIMENT:
        assert np.array_equal(p[k][..., :7], p["short_B"][..., :7])
    assert np.ptp(p["persistence"], axis=-1).max() == 0
    for k in (*BASES, "intercept", "shared"):
        assert np.array_equal(p[k][:-1, :, 1:], p[k][1:, :, :-1])
    assert max(float(np.max(a)) for a in p.values()) < 1500.0


def files(reg):
    p = STORAGE / reg
    return (
        p,
        {k: p / (k + ".npy") for k in METHODS},
        p / "metadata.npz",
        p / "ledger.json",
    )


def material(reg):
    _, paths, info, meta = files(reg)
    m = load(meta)
    assert m["code"] == fingerprint()
    for p in [info, *paths.values()]:
        assert digest(p) == m["output"][p.name]
    with np.load(info) as h:
        a = dict(h)
    d = {k: np.load(p, mmap_mode="r") for k, p in paths.items()}
    assert np.array_equal(a["origins"], ORIG) and np.array_equal(
        a["names"], frame(reg, "target").station
    )
    assert set(a["refs"]) <= set(a["planned"]) and not (
        set(a["names"]) & set(a["planned"])
    )
    return d, a


def issue():
    is_closed()
    assert not SEALED.exists()
    v = fingerprint()
    for reg in REGIONS:
        p, paths, info, meta = files(reg)
        if meta.exists():
            material(reg)
            continue
        p.mkdir(exist_ok=True, parents=True)
        d, a = generate(reg, ORIG)
        validate(d)
        np.savez(info, **a)
        for k, z in paths.items():
            np.save(z, d[k])
        assert v == fingerprint()
        write(
            meta,
            dict(
                region=reg,
                code=v,
                output={z.name: digest(z) for z in [*paths.values(), info]},
            ),
        )
        print("written", reg, len(d), a["clipping"], flush=True)
    inventory()


def inventory():
    rows = []
    for reg in REGIONS:
        d, a = material(reg)
        validate(d)
        _, paths, info, meta = files(reg)
        for f in [info, meta, *paths.values()]:
            rows.append(
                dict(
                    region=reg,
                    name=f.name,
                    targets=len(a["names"]),
                    starts=len(a["origins"]),
                    reference_sites=len(a["refs"]),
                    size=f.stat().st_size,
                    sha256=digest(f),
                )
            )
    t = pd.DataFrame(rows)
    if SEALED.exists():
        assert FORECASTS.exists()
    print("verified", table(FORECASTS, t), flush=True)
    return t


def audit():
    is_closed()
    assert not SEALED.exists()
    rows = []
    for reg in REGIONS:
        d, a = material(reg)
        for ix in TESTS:
            assert ORIG[ix] == CUT + ix
            p, b = generate(reg, ORIG[ix : ix + 1])
            for v in ("refs", "names", "scale", "planned"):
                np.testing.assert_array_equal(a[v], b[v])
            for u in ("signal", "lagged"):
                np.testing.assert_allclose(a[u][ix], b[u][0], rtol=0, atol=1.0e-5)
            for k in METHODS:
                diff = np.abs(p[k][0] - d[k][ix])
                assert diff.max() < 0.005, (reg, ix, k, diff.max())
                rows.append(
                    dict(
                        region=reg,
                        issue=ix,
                        model=k,
                        values=int(diff.size),
                        max_mm=np.max(diff),
                        mean_mm=np.mean(diff),
                    )
                )
        print(reg, len(rows), max(r["max_mm"] for r in rows), flush=True)
    print("audit", table(AUDIT, pd.DataFrame(rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("issue", "audit", "inventory"))
    v = ap.parse_args()
    {"issue": issue, "audit": audit, "inventory": inventory}[v.step]()
