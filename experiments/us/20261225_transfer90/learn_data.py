"""Cutoff-safe pseudo-query data and local station records for range-dependent models."""

import argparse
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from transfer_setup import HERE, ROOT, SEED
from observations import frame, training_refs
from daily import LAYOUTS, dump, sha, timeidx
from bank import kernels
from background import evaluation_set, seasonals
from compare import windows
from season import annual, xy
from separation import climatology, stored
from state import calendar, get, state

PREP = ROOT / "training"
SOURCES = ("cas", "west", "east", "japan")
START = {"cas": 2006, "west": 2012, "east": 2011, "japan": 2005}
END = 2016
TRAIN = 2012
NREF = 182
K = 24
GEOM = ("x", "y", "logdist", "height", "absh", "coast", "relief", "offset")
SIGNAL = (
    "observed",
    "day",
    "hour",
    "three",
    "six",
    "twelve",
    "prev",
    "hour_ok",
    "prev_ok",
)
RANK = 220


def blocks(reg):
    assert reg in SOURCES
    for yr in range(START[reg], END + 1):
        for j in range(len(LAYOUTS) if reg == "cas" else 4):
            yield yr, j


def split(r):
    # Never place an alias in the observed network of its own pseudo-query.
    groups = np.sort(r.physical_group.unique())
    codes = np.random.default_rng(SEED).permutation(groups)
    result = [r.physical_group.isin(a).to_numpy() for a in np.array_split(codes, 4)]
    assert (np.stack(result).sum(0) == 1).all()
    return result


@lru_cache(maxsize=3)
def data(reg):
    return training_refs(reg)


@lru_cache(maxsize=3)
def cas_records(layout):
    from state import source

    return source("cas", layout, END)


def inp(reg, yr, j):
    """Input to a single training year. Target labels are returned separately."""
    assert START[reg] <= yr <= END
    o = calendar(yr)
    n = o[-1] + 1
    if reg == "cas":
        layout = list(LAYOUTS)[j]
        r, z, h = cas_records(layout)
        f = get(yr, layout)
        y = f.pop("labels")
        _, r0, q, actual = evaluation_set(yr, layout)
        np.testing.assert_array_equal(y, actual)
        np.testing.assert_array_equal(r.station, r0.station)
        np.testing.assert_array_equal(f["stations"], q.station)
        f.update(stored(yr, layout))
        return f, z[:n], h[:n], r, q, y
    r, z, h = data(reg)
    hold = split(r)[j]
    q = r[hold].reset_index(drop=True)
    ref = r[~hold].reset_index(drop=True)
    zr = z[:n, ~hold]
    hr = h[:n, ~hold]
    f = state(zr, hr, ref, q, o, o[0])
    f.update(climatology(f, zr[: o[0]], ref, q))
    y = z[o[0] : n + 90, hold]
    assert y.shape == f["mu"].shape
    return f, zr, hr, ref, q, y


def local(f, z, h, r, q):
    """Select the nearest K references by pre-year eligibility, then mask each issue."""
    o = f["orig"]
    assert o.min() >= 365 and np.all(np.diff(o) == 1) and "labels" not in f
    assert set(r.station).isdisjoint(q.station) and o[-1] < len(z)
    stop = int(f["cut"])
    assert stop <= o.min()
    ok, beta, var = seasonals(z[:stop], stop, 4)
    ref = r[ok].reset_index(drop=True)
    np.testing.assert_array_equal(f["refs"], ref.station)
    m = len(ref)
    assert 1 <= m <= NREF
    d = xy(ref)[None, :, :] - xy(q)[:, None, :]
    km = np.linalg.norm(d, axis=2)
    ids = np.argsort(km, axis=1, kind="stable")[:, :K]
    if m < K:
        ids = np.pad(ids, [(0, 0), (0, K - m)], constant_values=NREF - 1)
    a = np.arange(len(q))[:, None]
    col = np.minimum(ids, m - 1)
    dx, dy = np.moveaxis(d[a, col], -1, 0)
    dist = km[a, col]
    dh = (ref.height.values[col] - q.height.values[:, None]) / 1000
    coast = np.log1p(ref.coast_km.values[col] / 50) - np.log1p(
        q.coast_km.values[:, None] / 50
    )
    relief = np.log1p(ref.rough.values[col] / 200) - np.log1p(
        q.rough.values[:, None] / 200
    )
    offset = ref.dheight.values[col] - q.dheight.values[:, None]
    coords = np.stack(
        [dx / 150, dy / 150, np.log1p(dist / 35), dh, abs(dh), coast, relief, offset],
        -1,
    )
    times = np.arange(o[0] - 1, o[-1] + 1)
    center = annual(times, 4) @ beta.T
    scale = np.sqrt(np.clip(annual(times, 2) @ var.T, 100.0, 6400.0))
    series = (z[times][:, ok] - center) / scale
    hourly = (h[o][:, ok, :] - z[o][:, ok, None]) / scale[1:, :, None]
    values = np.zeros((len(o), NREF, len(SIGNAL)), dtype="f4")
    now = np.isfinite(series[1:])
    values[:, :m, 0] = now
    values[:, :m, 1] = np.nan_to_num(series[1:])
    values[:, :m, 2:6] = np.nan_to_num(hourly)
    values[:, :m, 6] = np.nan_to_num(series[:-1])
    values[:, :m, 7] = np.isfinite(hourly).mean(-1)
    values[:, :m, 8] = np.isfinite(series[:-1])
    # Independent identity for the day-state projection.
    w, _ = kernels(q, ref)
    for j in (0, 4, 6, 12):
        v = values[:, :m, 0] @ w[:, j, :].T
        s = values[:, :m, 1] @ w[:, j, :].T
        daily = np.divide(s, v, out=np.zeros_like(v), where=v >= 1.0e-6)
        np.testing.assert_allclose(
            daily, f["bank"][:, :, 0, j], atol=2.0e-5, rtol=2.0e-5
        )
    assert np.isfinite(coords).all() and np.isfinite(values).all()
    if m < K:
        assert not values[:, NREF - 1].any()
    return dict(values=values, coords=coords.astype("f4"), ids=ids.astype("i2"))


def entry(reg, yr, j):
    return PREP / reg / f"{yr}_{j}"


def record(reg, yr, j):
    from neural import features, NCOL

    t = time.monotonic()
    dest = entry(reg, yr, j)
    dest.mkdir(exist_ok=True, parents=True)
    info = dest / "receipt.json"
    if info.is_file():
        row = json.loads(info.read_bytes())
        for tag in ["data", "design", "indices"]:
            assert (
                sha(dest / (tag + ".npy" if tag != "design" else "design.npz"))
                == row[tag]
            )
        return row
    f, z, h, r, q, y = inp(reg, yr, j)
    assert max(f["orig"]) + 90 < timeidx("2017-01-01")
    assert set(q.physical_group).isdisjoint(r.physical_group)
    d = local(f, z, h, r, q)
    x = features(f)
    truth = windows(y)
    mu = windows(f["mu"])
    sd = windows(f["scale"])
    valid = np.isfinite(truth).all(-1)
    assert RANK == NCOL
    indices = np.column_stack(np.where(valid)).astype("i4")
    full = np.column_stack([x[valid], (truth[valid] - mu[valid]) / sd[valid]]).astype(
        "f4"
    )
    assert np.isfinite(full).all()
    np.save(dest / "indices.npy", indices)
    np.save(dest / "data.npy", full)
    # The development cases use the same annual support, including partially valid dates.
    vals = {
        **d,
        "names": f["stations"],
        "origins": f["orig"],
        "refs": f["refs"],
        "y": y,
        **{k: f[k] for k in ("mu", "scale", "season", "twelve")},
    }
    if yr > TRAIN:
        vals["features"] = x
    np.savez(dest / "design.npz", **vals)
    result = dict(
        source=reg,
        year=yr,
        fold=j,
        windows=int(len(indices)),
        refs=len(f["refs"]),
        queries=len(q),
        visible_days=int(np.isfinite(y).sum()),
        eligible=int((np.isfinite(y).sum(0) >= 180).sum()),
        no_current=int(
            np.sum(
                ~d["values"][np.arange(len(x))[:, None, None], d["ids"][None], 0].any(
                    -1
                )
            )
        ),
        indices=sha(dest / "indices.npy"),
        design=sha(dest / "design.npz"),
        data=sha(dest / "data.npy"),
    )
    dump(result, info)
    print(
        reg,
        yr,
        j,
        len(indices),
        len(q),
        len(f["refs"]),
        round(time.monotonic() - t, 2),
        flush=True,
    )
    return result


def prepare(reg):
    rows = [record(reg, y, j) for y, j in blocks(reg)]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"learn_{reg}.csv", index=False)
    if reg == "cas":
        # Match all 2.879 million previously archived training vectors without a new ordering.
        from neural import NET

        base = np.load(NET / "training.npy", mmap_mode="r")
        pos = 0
        for y, j in blocks(reg):
            arr = np.load(entry(reg, y, j) / "data.npy", mmap_mode="r")
            np.testing.assert_array_equal(base[pos : pos + len(arr)], arr)
            pos += len(arr)
        assert pos == len(base)
    else:
        f = frame(reg, "reference")
        mask = split(f)
        pd.DataFrame(dict(station=f.station, fold=np.stack(mask).argmax(0))).to_csv(
            HERE / f"folds_{reg}.csv", index=False
        )
    print(reg, len(df), "records", df.windows.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("regions", choices=SOURCES, nargs="+")
    args = p.parse_args()
    for region in args.regions:
        prepare(region)
