"""Role-separated daily GNSS ZWD preparation. Read from the project root."""

import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GF = Path("artifacts/ground_field_v2")
OUT = GF / "horizon90"
DATA = GF / "data_v1"
RAW = Path("artifacts/legacy_layout/research_pipeline/data/pwv_data")
META = Path(
    "artifacts/legacy_layout/research_pipeline/studies/us_dense_zwd_20261105_v1/01_inventory/pwv_local/global_station_headers.csv"
)
CONTRACT = GF / "tongji_v3/formal_01/contract.json"
SPLIT = json.loads((HERE / "layouts.json").read_bytes())
if CONTRACT.exists():
    _contract = json.loads(CONTRACT.read_bytes())["split"]
    assert SPLIT["fit"] == _contract["fit"]
    assert all(_contract["layouts"][k] == v for k, v in SPLIT["layouts"].items())
LAYOUTS = {k: v for k, v in SPLIT["layouts"].items() if k.endswith("0.2")}
DAYS = pd.date_range("2000-01-01", "2021-12-31")
T0 = DAYS[0]


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timeidx(day):
    return (pd.Timestamp(day) - T0).days


def stations(role):
    f = pd.read_csv(HERE / "station_geometry.csv", float_precision="round_trip")
    return f[f.role == role].reset_index(drop=True)


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = (
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        + "\n"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(raw, encoding="utf8")
    os.replace(tmp, path)


RECENT = [1, 3, 6, 12]


def recent_means(hourly):
    """Trailing product-hour means within a day, retaining incomplete-day flags."""
    output = []
    for h in RECENT:
        v = hourly[..., -h:]
        n = np.isfinite(v).sum(-1)
        output.append(
            np.where(
                n >= h * 2 / 3,
                np.nansum(v, dtype="f8", axis=-1) / np.maximum(1, n),
                np.nan,
            )
        )
    return np.stack(output, axis=-1).astype("f4")


def read_one(args):
    """Filter by epoch before numeric conversion. No quality flag derived from PWV."""
    station, lo, hi = args[:3]
    path = RAW / (station.lower() + ".pwv.gz")
    with gzip.open(path, "rb") as f:
        b = f.read()
    z = b.split(b"+TROP/SOLUTION\n")[1].split(b"-TROP/SOLUTION")[0]
    head, lines = z.split(b"\n", 1)
    assert [x.strip(b"_") for x in head[1:].split()][:6] == [
        b"SITE",
        b"EPOCH",
        b"TROTOT",
        b"STDDEV",
        b"PWV",
        b"TROWET",
    ]
    # Fixed-width import. Validate alignments and use whitespace fallback per file.
    width = len(lines.split(b"\n", 1)[0]) + 1
    if len(lines) % width == 0 and width >= 47:
        m = np.frombuffer(lines, dtype="S1").reshape(-1, width)
        ok = (
            (m[:, -1] == b"\n")
            & (m[:, 8] == b":")
            & (m[:, 12] == b":")
            & (m[:, 18] == b" ")
            & (m[:, 39] == b" ")
            & (m[:, 46] == b" ")
        ).all()
    else:
        ok = False
    if ok:

        def col(i, j):
            return m[:, i:j].copy().view("S" + str(j - i)).ravel()

        yr = col(6, 8).astype("i4") + 2000
        assert (col(1, 5) == station.encode()).all()
        keep = (yr >= lo) & (yr <= hi)
        d = col(9, 12)[keep].astype("i4")
        sec = col(13, 18)[keep].astype("i4")
        value = pd.to_numeric(col(40, 46)[keep], errors="coerce").astype("f4")
        yr = yr[keep]
    else:
        rows = []
        for line in lines.splitlines():
            if not line.strip() or line.lstrip().startswith(b"*"):
                continue
            v = line.split(maxsplit=6)
            assert v[0] == station.encode()
            y, dy, sc = map(int, v[1].split(b":"))
            if y < 80:
                y += 2000
            if lo <= y <= hi:
                rows.append([y, dy, sc, v[5]])
        df = pd.DataFrame(rows, columns=["y", "dy", "sc", "v"])
        yr, d, sec = [df[k].to_numpy("i4") for k in ("y", "dy", "sc")]
        value = pd.to_numeric(df.v, errors="coerce").to_numpy("f4")
    start = (
        (np.arange(lo, hi + 2) - 1970)
        .astype("datetime64[Y]")
        .astype("datetime64[D]")
        .astype("i8")
    )
    index = yr - lo
    good = (
        (d >= 1)
        & (d <= np.diff(start)[index])
        & (sec >= 0)
        & (sec < 86400)
        & (sec % 3600 == 0)
    )
    iloc = ((start[index] - start[0] + d - 1) * 24 + sec // 3600)[good]
    zwd = value[good]
    zwd[(zwd < 0) | (zwd > 700) | ~np.isfinite(zwd)] = np.nan
    out = np.full((start[-1] - start[0]) * 24, np.nan, np.float32)
    out[iloc] = zwd
    if np.any(np.diff(iloc) <= 0):
        diff = ~np.isclose(out[iloc], zwd, atol=0, rtol=0, equal_nan=True)
        out[iloc[diff]] = np.nan
    day = out.reshape(-1, 24)
    count = np.isfinite(day).sum(1)
    daily = np.divide(np.nansum(day, axis=1, dtype="f8"), np.maximum(count, 1))
    daily[count < 18] = np.nan
    rec = (
        daily.astype("f4"),
        count.astype("u1"),
        dict(
            id=station,
            sha256=sha(path),
            hours=int(np.isfinite(day).sum()),
            days=int(np.isfinite(daily).sum()),
            fixed=bool(ok),
        ),
    )
    if len(args) > 3 and args[3] == "recent":
        return (*rec, recent_means(day))
    return rec


def collect(names, lo, hi, workers=6):
    args = [(s, lo, hi) for s in names]
    entries = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, e in enumerate(pool.map(read_one, args, chunksize=3)):
            entries.append(e)
            if j % 100 == 0:
                print(lo, hi, j + 1, "of", len(names), flush=True)
    return (
        np.column_stack([x[0] for x in entries]),
        np.column_stack([x[1] for x in entries]),
        [x[2] for x in entries],
    )


def prepare(role):
    if role not in ("train", "dev"):
        raise ValueError(role)
    meta = stations(role)
    im = np.array(SPLIT["fit"]) if role == "train" else np.arange(len(meta))
    names = meta.station.to_numpy()[im].tolist()
    assert not set(names) & set(stations("test").station)
    daily, count, entries = collect(names, 2000, 2019)
    # Optional independent validation against the pre-existing local hourly package.
    snapshot = DATA / (role + ".npy")
    if snapshot.exists():
        validate_hourly(snapshot, im, daily, count)
    else:
        print(
            "Archived hourly package unavailable, skipping historical equivalence check"
        )
    np.savez(OUT / (role + ".npz"), z=daily, count=count, ids=im, names=names)
    dump(entries, OUT / (role + "_input.json"))
    print(
        role,
        daily.shape,
        np.isfinite(daily).sum(),
        sum(e["fixed"] for e in entries),
        flush=True,
    )


def validate_hourly(snapshot, im, daily, count):
    src = np.load(snapshot, mmap_mode="r")[:, :, 0]
    for start in range(0, len(im), 50):
        ix = slice(start, start + 50)
        x = src[:, im[ix]].reshape(-1, 24, len(im[ix]))
        valid = np.isfinite(x).sum(1)
        expected = np.nansum(x, axis=1, dtype="f8") / np.maximum(valid, 1)
        expected[valid < 18] = np.nan
        np.testing.assert_array_equal(count[timeidx("2016-01-01") :, ix], valid)
        np.testing.assert_allclose(
            daily[timeidx("2016-01-01") :, ix],
            expected,
            rtol=1e-6,
            atol=1e-5,
            equal_nan=True,
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for role in ["train", "dev"]:
        prepare(role)
