"""Isolated reconstruction of eight previously analysed NGL networks.

Input archives stay inside their original roots. Only this package's verification
command may assemble hourly targets after the prediction record has been checked.
"""

from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import io
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from domain import GF, US, HERE, STORE, GEO, digest, dump, read, utc, immutable, table
from products import ngl_one, xyz, DIAGNOSTICS

LOCAL = STORE / "regional"
PUBLIC = BASE / "results"
START = utc("2020-01-01")
STOP = utc("2026-01-01")
FIRST = utc("2022-01-01")
REGIONS = (
    "east",
    "plains",
    "japan",
    "france",
    "iberia",
    "nordic",
    "australia",
    "zealand",
)
SOUTH = REGIONS[-2:]
MEMBERS = (17, 42)
REGISTRY = {
    "transfer": (
        "geometry",
        "geography",
        "stream",
        "target",
        ("east", "japan"),
        88,
        64,
    ),
    "calendar": (
        "static",
        "surface",
        "issues",
        "targets",
        ("france", "iberia", "plains", "nordic"),
        80,
        56,
    ),
    "pacific": ("static", "terrain", "reference", "target", SOUTH, 64, 40),
}


def config(reg):
    for project, (frame, source, first, last, regions, n, m) in REGISTRY.items():
        if reg in regions:
            root = {
                "transfer": GF / "transfer90/ngl",
                "calendar": STORE.parent,
                "pacific": STORE.parent / "pacific",
            }[project]
            return (
                US / f"20261225_{project}90",
                root,
                frame,
                source,
                first,
                last,
                n,
                m,
            )
    raise KeyError(reg)


def positions(reg):
    exp, _, name, metadata, _, _, n, m = config(reg)
    fn = exp / (name + ".csv")
    assert digest(fn) == read(exp / (metadata + ".json"))["output"]
    df = pd.read_csv(fn, dtype={"station": str}, float_precision="round_trip")
    df = df[df.region == reg]
    assert df.station.is_unique and set(df.role) == {"reference", "target"}
    src, targets = [
        df[df.role == p].reset_index(drop=True) for p in ("reference", "target")
    ]
    assert (len(src), len(targets)) == (n, m)
    for t in src, targets:
        assert np.isfinite(t[GEO].values).all()
        np.testing.assert_allclose(t.height, 3000 * t.sz, atol=0.001)
        np.testing.assert_allclose(t[["x", "y"]], 1e6 * t[["sx", "sy"]], atol=0.2)
    return src, targets


def cartesian(t):
    return xyz(t.lat.to_numpy(), t.lon.to_numpy(), np.zeros(len(t))).T / 1000


def folds(reg):
    g, _ = positions(reg)
    rng = np.random.default_rng(251237 + REGIONS.index(reg))
    return rng.permutation(len(g)) % 8


def inventory():
    western = pd.read_csv(GF / "data_v1/split.csv", dtype={"station": str})
    new = pd.read_csv(HERE / "queries.csv", dtype={"station": str})
    old = pd.concat([western, new], ignore_index=True)
    prior = set(old.station)
    seen = set()
    report = []
    order = []
    for r in REGIONS:
        a, b = positions(r)
        neighbourhood = pd.concat([a, b])
        names = set(neighbourhood.station)
        assert not (seen & names or prior & names)
        seen.update(names)
        q = cartesian(b)
        x = cartesian(a)
        smallest = cdist(x, q).min(0)
        min_w = cdist(np.vstack([x, q]), cartesian(old)).min()
        self_dist = cdist(x, x) + np.eye(len(x)) * 1e8
        assert min_w > 5 and smallest.min() > 5 and self_dist.min() > 1
        EX, _, filename, _, ref, tg, _, _ = config(r)
        receipt = read(EX / "release_receipt.json")
        assert digest(EX / "seal.json") == receipt.get(
            "seal_sha256", receipt.get("seal")
        )
        report.append(
            dict(
                region=r,
                references=len(a),
                queries=len(b),
                nearest_min=float(smallest.min()),
                nearest_median=float(np.median(smallest)),
                min_ref_pair=float(self_dist.min()),
                min_western=float(min_w),
                median_lon=float(a.lon.median()),
                daily_shift_deg=(float(a.lon.median()) + 117.5 + 180) % 360 - 180,
                annual_shift_deg=180 if r in SOUTH else 0,
                height_max=float(b.height.max()),
                frame=digest(EX / (filename + ".csv")),
                ref_table=digest(EX / (ref + "_sources.csv")),
                query_table=digest(EX / (tg + "_sources.csv")),
                release=digest(EX / "release_receipt.json"),
            )
        )
        order.append(a[["region", "station"]].assign(fold=folds(r)))
    assert len(seen) == 1056
    table(BASE / "regions.csv", pd.DataFrame(report))
    table(BASE / "reference_folds.csv", pd.concat(order, ignore_index=True))
    return pd.DataFrame(report)


def timetable(start, end):
    days = np.arange(start, end, 24)
    return days + np.arange(len(days)) % 24


def timeline(part):
    if part == "2021":
        times = timetable(utc("2021-01-01"), FIRST)
        return times[times + 6 < FIRST]
    assert part == "2022-25"
    return timetable(FIRST, STOP)


def tasks(region, role):
    exp, root, _, _, a, b, _, _ = config(region)
    assert role in ("reference", "target")
    ref = role == "reference"
    info = a if ref else b
    site = positions(region)[0 if ref else 1]
    register = pd.read_csv(
        exp / (info + "_sources.csv"), dtype={"station": str}, keep_default_na=False
    )
    group = region + "_" + role
    lookup = register[register.group == group].set_index(
        ["year", "station"], verify_integrity=True
    )
    for y in range(2020 if ref else 2022, 2026):
        for s in site.itertuples():
            row = lookup.loc[(y, s.station)]
            path = root / group / f"{s.station}.{y}.trop.zip"
            assert row.status in (200, 404)
            if row.status == 200:
                assert path.stat().st_size == row.bytes and len(row.sha256) == 64
            else:
                path = None
            yield (group, s.station, y, xyz(s.lat, s.lon, s.height), path, row.sha256)


def file_for(r, role):
    return LOCAL / role / f"{r}.npz"


def save(path, **data):
    buf = io.BytesIO()
    np.savez(buf, **data)
    immutable(path, buf.getvalue())
    return digest(path)


def daily_check(r, role, z, names, start):
    exp, root, _, _, a, b, _, _ = config(r)
    info = a if role == "reference" else b
    path = (root.parent if root.name == "ngl" else root) / "series" / f"{r}_{info}.npz"
    assert digest(path) == read(exp / (info + "_inputs.json"))[r]["series"]
    with np.load(path) as history:
        k = (start - utc("2000-01-01")) // 24 - int(history["start"])
        mapping = pd.Index(history["names"]).get_indexer(names)
        assert min(mapping) >= 0 and k >= 0
        archived = history["z"][k : k + len(z), mapping]
        np.testing.assert_array_equal(z, archived)
    return int(np.isfinite(archived).sum())


def reconstruct(pool, reg, role):
    dest = file_for(reg, role)
    receipt = dest.with_suffix(".json")
    if receipt.exists():
        return verify(reg, role)
    src, dst = positions(reg)
    names = (src if role == "reference" else dst).station.to_numpy(str)
    start = START if role == "reference" else FIRST
    y0 = 2020 if role == "reference" else 2022
    data = np.full(((STOP - start) // 24, 24, len(names)), np.nan, dtype=np.float32)
    daily = np.full((len(data), len(names)), np.nan, dtype=np.float32)
    qc = []
    for i, (mean, _, diag, _, _, h) in enumerate(
        pool.map(ngl_one, tasks(reg, role), chunksize=3)
    ):
        a, b = divmod(i, len(names))
        assert (
            diag["year"] == y0 + a
            and diag["station"] == names[b]
            and diag["bad_format"] == 0
        )
        k = (utc(f"{a+y0}-01-01") - start) // 24
        daily[k : k + len(mean), b] = mean
        data[k : k + len(mean), :, b] = h
        qc.append(diag)
    assert len(qc) == (2026 - y0) * len(names)
    count = daily_check(reg, role, daily, names, start)
    z = data.reshape(-1, len(names))
    n_hours = int(np.isfinite(z).sum())
    assert count == sum(d["available"] for d in qc)
    assert n_hours == sum(d["valid_hours"] for d in qc)
    df = pd.DataFrame(qc)
    table(dest.with_suffix(".csv"), df)
    item = dict(
        region=reg,
        role=role,
        start=start,
        days=count,
        hours=n_hours,
        files=int(df.archive.sum()),
        absent=int(len(qc) - df.archive.sum()),
        series=save(dest, z=z, names=names, start=start),
        table=digest(dest.with_suffix(".csv")),
    )
    dump(receipt, item)
    return item


def verify(r, role):
    f = file_for(r, role)
    info = read(f.with_suffix(".json"))
    assert info["region"] == r and info["role"] == role
    assert info["series"] == digest(f) and info["table"] == digest(
        f.with_suffix(".csv")
    )
    return info


def prepare(role="reference", workers=4):
    if role == "target":
        from regional_seal import require_record

        require_record()
    inventory()
    info = []
    logs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for reg in REGIONS:
            record = reconstruct(pool, reg, role)
            print(role, reg, record["hours"], record["days"], flush=True)
            info.append(record)
            d = pd.read_csv(file_for(reg, role).with_suffix(".csv"))
            logs.append(
                d.groupby(["role", "year"])[["archive", *DIAGNOSTICS]]
                .sum()
                .reset_index()
            )
    output = BASE if role == "reference" else PUBLIC
    table(output / (role + "_index.csv"), pd.DataFrame(info))
    table(output / (role + "_qc.csv"), pd.concat(logs, ignore_index=True))


@lru_cache(maxsize=8)
def reference(reg):
    src, tgt = positions(reg)
    info = verify(reg, "reference")
    assert (
        info["series"]
        == pd.read_csv(BASE / "reference_index.csv")
        .set_index("region")
        .loc[reg, "series"]
    )
    with np.load(file_for(reg, "reference")) as packet:
        np.testing.assert_array_equal(packet["names"], src.station)
        assert int(packet["start"]) == START
        z = packet["z"]
    assert len(z) == STOP - START
    z.flags.writeable = False
    return src, tgt, z


def context(reg, fold=None):
    """Yield (reference-only input, schedule positions, query indices)."""
    g, q, z = reference(reg)
    if fold is None:
        ids = np.arange(len(q))
        ts = timeline("2022-25")
    else:
        ids = np.flatnonzero(folds(reg) == fold)
        q = g.iloc[ids]
        ts = timeline("2021")
        z = z[: FIRST - START].copy()
        z[:, ids] = np.nan
    idx = np.flatnonzero(np.isfinite(z[ts - START]).sum(1) >= 24)
    data = dict(
        g=g[GEO].to_numpy("f4"), q=q[GEO].to_numpy("f4"), z=z, start=START, ts=ts[idx]
    )
    assert len(idx) > 0 and min(data["ts"]) >= START + 336
    if fold is not None:
        assert max(data["ts"]) + 6 < FIRST and not np.isfinite(z[:, ids]).any()
    return data, idx, ids


def labels(z, ts, start):
    ix = ts[:, None] + np.arange(7)[None] - start
    assert ix.min() >= 0
    y = z[np.minimum(ix, len(z) - 1)].transpose(0, 2, 1).copy()
    return np.where((ix < len(z))[:, None], y, np.nan).astype(float)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["inventory", "reference", "target"])
    cli.add_argument("--workers", default=5, type=int)
    cmd = cli.parse_args()
    if cmd.action == "inventory":
        print(inventory().iloc[:, :10].round(2).to_string(index=False))
    else:
        prepare(cmd.action, cmd.workers)
