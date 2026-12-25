"""Sources and fixed times. This module has no target-series reader."""

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
US = HERE.parent
H = US / "20261224_horizon90"
ROOT = HERE.parents[2]
GF = ROOT / "artifacts/ground_field_v2"
WORK = GF / "field_learning"
STORE = Path(os.environ.get("ZWD_FIELD_CACHE", WORK / "external"))
HIST = GF / "horizon90"
GEO = "sx sy sz slope_e slope_n rough500 dheight coast500".split()
# Keep the field study's own modules ahead of the daily forecast utilities.
sys.path.append(str(H))


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def immutable(p, buf):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.is_file():
        if p.read_bytes() != buf:
            raise ValueError(f"Changed record {p.name}")
    else:
        with p.open("xb") as f:
            f.write(buf)


def dump(p, rec):
    immutable(
        p, (json.dumps(rec, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    )


def table(p, df):
    immutable(
        p, df.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    )


def frame():
    from products import properties

    assert digest(HERE / "queries.csv") == read(HERE / "sampling.json")["selected_sha"]
    targets = pd.read_csv(HERE / "queries.csv", dtype={"station": str})
    sources = properties("references")
    assert len(targets) == 150 and len(sources) == 182
    assert set(targets.station).isdisjoint(sources.station)
    return sources, targets


def utc(day):
    return int(np.datetime64(day, "h").astype(int))


def schedule():
    day = np.arange(utc("2025-01-01"), utc("2026-11-01"), 24)
    return (
        day[:, None] + np.arange(0, 24, 6) + (np.arange(len(day)) % 6)[:, None]
    ).ravel()


def collect():
    """Reassemble the 2026 input hours from the frozen reference archives."""
    from products import ngl_one, xyz

    STORE.mkdir(exist_ok=True, parents=True)
    ref, q = frame()
    previous = HIST / "series/references.npz"
    expected = read(US / "20261225_forecast_evidence/ngl_replay/receipt.json")["inputs"]
    assert digest(previous) == next(
        r["digest"] for r in expected if r["role"] == "references"
    )
    with np.load(previous) as g:
        assert np.array_equal(g["names"], ref.station.values)
        history = g["hourly"].transpose(0, 2, 1).reshape(-1, len(ref))
        assert len(history) == utc("2026-01-01") - utc("2021-01-01")
    files = (
        pd.read_csv(H / "input_ngl.csv", dtype={"site": str}, keep_default_na=False)
        .query("role=='references26'")
        .set_index("site")
    )
    assert len(files) == len(ref)
    tasks = []
    for row in ref.itertuples():
        k = row.station
        r = files.loc[k]
        path = HIST / f"ngl/references26/{k}.2026.trop.zip" if r.status == 200 else None
        assert r.status in (200, 404)
        tasks.append(
            ("references26", k, 2026, xyz(row.lat, row.lon, row.height), path, r.sha256)
        )
    with ProcessPoolExecutor(max_workers=4) as pool:
        series = list(pool.map(ngl_one, tasks, chunksize=2))
    with np.load(HIST / "series/references26.npz") as g:
        np.testing.assert_array_equal(g["names"], ref.station)
        np.testing.assert_allclose(
            np.column_stack([item[0] for item in series])[: len(g["z"])],
            g["z"],
            atol=0,
            rtol=0,
        )
    assert sum(t[2]["bad_format"] for t in series) == 0
    new = np.stack([item[-1] for item in series], axis=-1).reshape(-1, len(ref))
    start = utc("2024-12-01")
    z = np.concatenate(
        [
            history[start - utc("2021-01-01") :],
            new[: utc("2026-11-02") - utc("2026-01-01")],
        ],
        axis=0,
    )
    issue = schedule()
    count = np.isfinite(z[issue - start]).sum(axis=1)
    ts = issue[count >= 24]
    assert ts.min() - 336 >= start and ts.max() + 6 < start + len(z)
    dest = STORE / "references.npz"
    import io

    buf = io.BytesIO()
    np.savez(
        buf,
        z=z,
        g=ref[GEO].values.astype("f4"),
        q=q[GEO].values.astype("f4"),
        names=q.station.to_numpy(str),
        refs=ref.station.to_numpy(str),
        start=start,
        ts=ts,
    )
    immutable(dest, buf.getvalue())
    report = dict(
        packed=digest(dest),
        sources=digest(H / "input_ngl.csv"),
        first_product=digest(previous),
        queries=digest(HERE / "queries.csv"),
        plan=digest(HERE / "evaluation_plan.json"),
        proposed=len(issue),
        eligible=len(ts),
        n_reference=len(ref),
        n_sites=len(q),
        count_quantiles=np.quantile(count, [0, 0.05, 0.5, 0.95, 1]).tolist(),
        n_2025=int((ts < utc("2026-01-01")).sum()),
        n_2026=int((ts >= utc("2026-01-01")).sum()),
        refit=False,
    )
    dump(HERE / "reference_snapshot.json", report)
    print(report)


def inputs():
    report = read(HERE / "reference_snapshot.json")
    path = STORE / "references.npz"
    assert digest(path) == report["packed"]
    assert digest(HERE / "queries.csv") == report["queries"]
    assert digest(HERE / "evaluation_plan.json") == report["plan"]
    with np.load(path) as f:
        a = dict(f)
    assert set(a["names"]).isdisjoint(a["refs"]) and len(a["ts"]) == report["eligible"]
    return a


if __name__ == "__main__":
    collect()
