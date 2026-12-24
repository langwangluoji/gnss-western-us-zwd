"""Time-forward calibration of complete-window uncertainty at unseen GNSS positions."""

import argparse
from functools import lru_cache
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from archive_design import DOMAINS, HERE, RAW, X, sha, dump
from calendar_inputs import annual_stop, hours_end, references
from calibration_folds import assignments
from casework import prepare
from compare import windows
from issue_set import trials
from probability import NAMES, GRID
from season import xy
from spec import BANDS, PRIMARY
from verification import eligibility, ENDPOINTS

YEARS = tuple(range(2013, 2026))
WINDOWS = ("D1", "D1-7", *PRIMARY)
LAWS = ("external", "pooled", "regional", "past_pool", "past_region", "strata")
HOME = RAW / "distribution"
KINDS = np.arange(4, dtype=int)
NAMES_IX = [list(NAMES).index(k) for k in WINDOWS]


def classify(km, rough):
    return 2 * (np.asarray(km) > 75).astype(int) + (np.asarray(rough) > 150).astype(int)


def target_class(info):
    return classify(
        info["eligible_km"], info["geo"][:, info["fields"].tolist().index("rough")]
    )


def complete(y):
    return eligibility(windows(y), np.isfinite(y).sum(0), restriction="complete")[
        ..., ENDPOINTS.index("D1-90")
    ]


def sample_path(r, y):
    assert y in YEARS and r in DOMAINS
    return HOME / f"refs_{r}_{y}.npz"


def output(c):
    return HOME / f"laws_{c.path.name}.npz"


def key(reg, y):
    files = [
        "calibration_folds.py",
        "calendar_inputs.py",
        "regional_law.py",
        "make_issues.py",
        "uncertainty_plan.json",
        "assignments.csv",
        "before_inputs.json",
        "static.csv",
    ]
    if y >= 2017:
        files.append("issues_inputs.json")
    return dict(
        region=reg,
        year=y,
        inputs={k: sha(HERE / k) for k in files},
        transfer=sha(X / "carry_selection.json"),
        assignment=assignments(reg).tolist(),
    )


def examples(reg, y, models):
    from make_issues import near

    dest = sample_path(reg, y)
    info = dest.with_suffix(".json")
    if info.is_file():
        meta = json.loads(info.read_bytes())
        assert meta["sha256"] == sha(dest) and meta["identity"] == key(reg, y)
        return
    f, z, h = references(reg, annual_stop(y))
    o = hours_end(y)
    n = o[-1] + 1
    items = []
    for k in range(4):
        pick = assignments(reg) == k
        r = f[~pick].reset_index(drop=True)
        q = f[pick].reset_index(drop=True)
        net = (z[:n, ~pick], h[:n, ~pick], r, q, o, int(o[0]))
        d = prepare(net)
        future = z[o[0] :, pick]
        use = complete(future)
        if not use.any():
            continue
        p = windows(d["season"]).copy()
        p[..., :7] = near(net, d, models, "cpu")
        residual = windows(future)[use].astype(float) - p[use]
        scale = windows(d["scale"])[use].astype(float)
        assert np.isfinite(residual).all() and scale.min() > 0.0
        classes = classify(
            cdist(xy(q), xy(r[r.station.isin(d["refs"])])).min(1), q.rough.to_numpy()
        )
        j = np.nonzero(use)[1]
        errors = []
        for name in WINDOWS:
            lo, hi = BANDS[name]
            sl = slice(lo - 1, hi)
            errors.append(residual[:, sl].sum(1) / scale[:, sl].sum(1))
        items.append(
            dict(
                ids=np.flatnonzero(pick)[j], group=classes[j], z=np.column_stack(errors)
            )
        )
    combined = {k: np.concatenate([v[k] for v in items]) for k in items[0]}
    assert len(combined["ids"]) > 0 and np.isfinite(combined["z"]).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **combined)
    os.replace(tmp, dest)
    counts = [int((combined["group"] == k).sum()) for k in KINDS]
    dump(
        dict(
            identity=key(reg, y),
            sha256=sha(dest),
            sites=len(np.unique(combined["ids"])),
            paths=len(combined["ids"]),
            counts=counts,
        ),
        info,
    )
    print(reg, y, len(combined["ids"]), counts, flush=True)


@lru_cache(maxsize=60)
def stored(reg, y):
    p = sample_path(reg, y)
    doc = json.loads(p.with_suffix(".json").read_bytes())
    assert doc["sha256"] == sha(p) and doc["identity"] == key(reg, y)
    with np.load(p) as f:
        return dict(f)


def archive(regions, years):
    import torch
    from fit_responses import configure
    from make_issues import local_models

    configure(42)
    torch.set_num_threads(3)
    HOME.mkdir(exist_ok=True, parents=True)
    models = local_models("cpu")
    for reg in regions:
        for y in years:
            examples(reg, y, models)


def sample(regions, end, group=None):
    arrays = []
    unique = set()
    n_years = set()
    for reg in regions:
        for y in YEARS:
            if y >= end:
                continue
            d = stored(reg, y)
            keep = (
                np.ones(len(d["ids"]), bool) if group is None else d["group"] == group
            )
            if not keep.any():
                continue
            ids = d["ids"][keep]
            u, idx, num = np.unique(ids, return_inverse=True, return_counts=True)
            w = 1.0 / (num[idx] * len(u))
            assert abs(w.sum() - 1.0) < 1.0e-8
            arrays.append((d["z"][keep], w))
            unique.update((reg, j) for j in u)
            n_years.add(y)
    if not arrays:
        return None
    a, b = zip(*arrays)
    z = np.concatenate(a)
    weight = np.concatenate(b) / len(b)
    assert max(n_years) < end and np.isclose(weight.sum(), 1.0)
    return dict(
        z=z,
        w=weight,
        sites=len(unique),
        years=len(n_years),
        paths=len(z),
        last=max(n_years),
    )


def grid(pool):
    """Weighted inverse CDF by linear interpolation through interval midpoints."""
    a, w = pool["z"], pool["w"]
    q = []
    for col in a.T:
        ix = np.argsort(col, kind="stable")
        v = w[ix]
        assert (v > 0.0).all() and np.isclose(v.sum(), 1.0)
        q.append(np.interp(GRID, np.cumsum(v) - v / 2, col[ix]))
    q = np.array(q)
    assert np.all(np.diff(q, axis=-1) >= 0)
    return q


def mix(base, sub):
    ok = sub is not None and sub["sites"] >= 8 and sub["years"] >= 3
    if not ok:
        return base, False
    return dict(
        z=np.vstack([base["z"], sub["z"]]),
        w=0.5 * np.concatenate([base["w"], sub["w"]]),
    ), True


@lru_cache(maxsize=12)
def pooled(end):
    return grid(sample(DOMAINS, end))


def forecast(c, external):
    reg = c.region
    year = c.year
    initial = sample([reg], 2017)
    bank = sample([reg], year)
    outputs = dict(
        external=external,
        pooled=pooled(2017),
        regional=grid(initial),
        past_pool=pooled(year),
        past_region=grid(bank),
    )
    subgroups = []
    checks = []
    for k in KINDS:
        sub = sample([reg], year, k)
        d, active = mix(bank, sub)
        subgroups.append(grid(d))
        checks.append(
            dict(
                region=reg,
                year=year,
                group=int(k),
                active=active,
                bank_end=bank["last"],
                bank_paths=bank["paths"],
                **{
                    name: sub[name] if sub else 0
                    for name in ("sites", "years", "paths")
                },
            )
        )
    outputs["strata"] = np.stack(subgroups)
    p = output(c)
    assert tuple(outputs) == LAWS
    if p.exists():
        with np.load(p) as saved:
            for name, array in outputs.items():
                np.testing.assert_array_equal(saved[name], array)
    else:
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **outputs)
        os.replace(tmp, p)
    return checks


def finalize():
    from temporal_law import load

    q = load()[0]["projection"]["q"][NAMES_IX]
    digests = []
    for reg in DOMAINS:
        for y in YEARS:
            v = stored(reg, y)
            p = sample_path(reg, y)
            digests.append(
                dict(
                    region=reg,
                    year=y,
                    sites=len(np.unique(v["ids"])),
                    paths=len(v["ids"]),
                    file=p.name,
                    sha256=sha(p),
                )
            )
    table = []
    checks = []
    for c in trials():
        checks.extend(forecast(c, q))
        p = output(c)
        table.append(
            dict(
                region=c.region,
                year=c.year,
                last_calibration=c.year - 1,
                file=p.name,
                sha256=sha(p),
            )
        )
        print("calibrated", c.region, c.year, flush=True)
    for vals, name in [
        (digests, "law_sources"),
        (table, "law_grids"),
        (checks, "law_support"),
    ]:
        pd.DataFrame(vals).to_csv(
            HERE / (name + ".csv"), index=False, lineterminator="\n"
        )


def get(c):
    p = output(c)
    expect = pd.read_csv(HERE / "law_grids.csv").set_index("file").loc[p.name]
    assert sha(p) == expect.sha256 and expect.last_calibration < c.year
    with np.load(p) as f:
        laws = dict(f)
    assert tuple(laws) == LAWS and all(np.isfinite(v).all() for v in laws.values())
    return laws


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["archive", "calibrate"])
    parser.add_argument("--regions", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    args = parser.parse_args()
    if args.step == "archive":
        archive(args.regions, args.years)
    else:
        finalize()
