"""Encode and audit lead-31 to lead-90 responses without reading any target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd

from archive_design import HERE, RAW, DOMAINS, sha
from calendar_inputs import ALL
from issue_set import network, trials
from annual_surface import build
from contrast_fit import load
from contrast_state import inputs, update, POINT, LAW, LIMIT
from verification import save_table

HOME = RAW / "contrast"
OUTPUT = HERE / "contrast_arrays.csv"
PREFIX = HERE / "contrast_prefix.csv"


def file(c):
    return HOME / f"{c.region}_{c.year}.npz"


def predictions(net, region, model):
    z, _, r, q, o, cut = net
    s = build(z[:cut], r, q, o, cut)
    values = update(inputs(s, z, q, region), inputs(s, z, q, region, True), model)
    return values, s.scale


def restore(cycle, sd, x):
    """The complete daily trajectory is early for D1-30 and this formula for D31-90."""
    out = cycle.copy()
    out += sd * x[..., None]
    return np.maximum(out, 0.0)


def issue(c):
    model = load()
    main, scale = predictions(network(c), c.region, model)
    assert all(v.shape == (len(c.orig), len(c.query())) for v in main.values())
    p = file(c)
    if p.is_file():
        with np.load(p) as a:
            for k, v in main.items():
                np.testing.assert_array_equal(a[k], v)
    else:
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **main)
        os.replace(tmp, p)
    # A separately implemented reconstruction must reproduce the primary raw direction.
    from compare import windows

    np.testing.assert_allclose(scale, c.info()["scale"], atol=1.0e-4)
    sd = windows(scale)[..., 30:]
    cycle = c.read("calendar")[..., 30:]
    np.testing.assert_allclose(
        restore(cycle, sd, main["original"]),
        c.read("dynamic")[..., 30:],
        atol=0.0005,
        rtol=0.0,
    )
    ids = np.arange(1, len(c.query()), 8)
    checks = []
    for i in (0, 59, len(c.orig) // 2, len(c.orig) - 1):
        one, _ = predictions(network(c, i, ids), c.region, model)
        for k, v in one.items():
            diff = np.abs(v[0] - main[k][i, ids])
            assert np.max(diff) < 0.000001
            checks.append(
                dict(
                    region=c.region,
                    year=c.year,
                    issue=i,
                    field=k,
                    count=diff.size,
                    error=diff.max(),
                )
            )
    print("amplitudes", c.region, c.year, flush=True)
    return dict(
        region=c.region, year=c.year, file=p.name, sha256=sha(p), bytes=p.stat().st_size
    ), checks


def read(c, frame=None):
    if frame is None:
        frame = pd.read_csv(OUTPUT)
    p = file(c)
    r = frame[(frame.region == c.region) & (frame.year == c.year)].iloc[0]
    assert p.name == r.file and sha(p) == r.sha256
    with np.load(p) as f:
        v = dict(f)
    assert tuple(v) == (*POINT, *LAW) and all(
        np.isfinite(a).all() and a.shape == (len(c.orig), 56) for a in v.values()
    )
    b = v["var_base"]
    assert b.min() > 0.0
    for k in ("var_current", "var_previous"):
        assert (np.abs(np.log(v[k] / b)) <= LIMIT + 1.0e-8).all()
    return v


def confirm():
    load()
    table = pd.read_csv(OUTPUT)
    assert len(table) == len(ALL) * len(DOMAINS)
    assert not table.duplicated(["region", "year"]).any()
    for c in trials():
        read(c, table)
    d = pd.read_csv(PREFIX)
    assert len(d) == len(table) * 4 * (len(POINT) + len(LAW))
    assert not d.duplicated(["region", "year", "field", "issue"]).any()
    assert d.error.max() < 1.0e-6 and (d["count"] == 7).all()
    return dict(
        files=len(table),
        bytes=int(table.bytes.sum()),
        values_checked=int(d["count"].sum()),
        maximum_difference=float(d.error.max()),
    )


def run(workers):
    HOME.mkdir(exist_ok=True, parents=True)
    receipts = []
    checks = []
    with ProcessPoolExecutor(workers) as pool:
        for meta, part in pool.map(issue, trials()):
            receipts.append(meta)
            checks.extend(part)
    save_table(pd.DataFrame(receipts), OUTPUT.stem, HERE)
    pd.DataFrame(checks).to_csv(
        PREFIX, index=False, lineterminator="\n", float_format="%.12g"
    )
    print(confirm(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    run(p.parse_args().workers)
