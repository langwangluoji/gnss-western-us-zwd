"""Apply fixed western estimators in external local coordinates.

A deterministic rotation acts only on the two clock harmonics. Nominal times
always index the original measurements. This script does not load regional
verification data or western held observations.
"""

from contextlib import contextmanager
import time
import gc
import argparse
import math
import numpy as np
import pandas as pd
import torch as t

from frames import (
    BASE,
    REGIONS,
    SOUTH,
    LOCAL,
    MEMBERS,
    context,
    positions,
    reference,
    save,
    digest,
    table,
    read,
    dump,
    timeline,
)
from predict import load, infer, net

NETS = (
    "111",
    "011",
    "101",
    "110",
    "full_raw",
    "full_relative",
    "attention",
    "wave",
    "continued",
)
SYNC = ("111", "full_relative", "attention")
SHORT = {"111": "graph", "full_relative": "relative", "attention": "attention"}
DEST = LOCAL / "issued"


def rotations(reg, mode):
    if mode == "utc":
        return 0.0, 0.0
    assert mode in ("aligned", "diurnal", "season")
    ref, _ = positions(reg)
    solar = (float(ref.lon.median()) + 117.5 + 180) % 360 - 180
    half = 180.0 if reg in SOUTH else 0.0
    return (
        math.radians(solar) if mode != "season" else 0.0,
        math.radians(half) if mode != "diurnal" else 0.0,
    )


def harmonic(h, day, annual):
    return t.stack(
        [
            f((h % length).float() * (2 * math.pi / length) + a)
            for length, a in [(24, day), (8766, annual)]
            for f in (t.sin, t.cos)
        ],
        -1,
    )


@contextmanager
def shift(reg, mode):
    original = net.clocks, net.clock
    if mode != "utc":
        offsets = rotations(reg, mode)

        def phased(hour):
            return harmonic(hour, *offsets)

        net.clocks = net.clock = phased
    try:
        yield
    finally:
        net.clocks, net.clock = original


def models(region):
    yield from ((k, k, "utc") for k in NETS)
    for k in SYNC:
        yield SHORT[k] + "_aligned", k, "aligned"
    if region in SOUTH:
        for mode in ("diurnal", "season"):
            for k in SYNC[:2]:
                yield SHORT[k] + "_" + mode, k, mode


def run_cv(m, reg, device):
    src, _, _ = reference(reg)
    out = np.full((len(timeline("2021")), len(src), 7), np.nan, "f4")
    for fold in range(8):
        data, ix, ids = context(reg, fold)
        p = infer(m, "full_relative", data, bsize=12, device=device)[0]
        assert np.isfinite(p).all() and p.shape == (len(ix), len(ids), 7)
        out[np.ix_(ix, ids)] = p
    return out


def apply(reg, name, tag, mode, seed, device):
    start = time.monotonic()
    path = DEST / reg / f"{name}_{seed}.npz"
    record = path.with_suffix(".json")
    source = digest(BASE / "apply_fields.py")
    data, ix, ids = context(reg)
    if record.exists():
        info = read(record)
        assert digest(path) == info["data"] and info["source"] == source
        return info
    if (BASE / "forecast_record.json").exists() or (LOCAL / "target").exists():
        raise ValueError("Already recorded")
    data["z"] = data["z"].copy()
    model, weights = load(tag, seed, device=device)
    with shift(reg, mode):
        p = infer(model, tag, data, bsize=12, device=device)[0]
        assert p.shape == (len(ix), len(ids), 7)
        store = {"p": p, "ts": data["ts"]}
        if name == "relative_aligned":
            store["cv"] = run_cv(model, reg, device)
    sha = save(path, **store)
    item = dict(
        region=reg,
        name=name,
        tag=tag,
        phase=mode,
        seed=seed,
        device=device,
        source=source,
        data=sha,
        weights=weights,
        origin_count=len(ix),
        sites=len(ids),
    )
    dump(record, item)
    print(
        reg,
        name,
        seed,
        len(ix),
        sha[:10],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    del model
    gc.collect()
    if device == "cuda":
        t.cuda.empty_cache()
    return item


def check(reg, device="cpu"):
    """Invariance to future values and a regression check for clock rotations."""
    sample, _, _ = context(reg)
    d = {**sample, "ts": sample["ts"][:8], "z": sample["z"].copy()}
    end = 1 + int(d["ts"][-1] - d["start"])
    utc = net.clocks
    source = t.tensor([0, 245, 870, 500062, 500192])
    t.testing.assert_close(utc(source), harmonic(source, 0, 0), atol=0, rtol=0)
    for key in SYNC:
        model, _ = load(key, 17, device)
        baseline = infer(model, key, d, bsize=4, device=device)[0]
        with shift(reg, "aligned"):
            val = infer(model, key, d, bsize=4, device=device)[0]
            endcheck = infer(
                model, key, {**d, "z": d["z"][:end]}, bsize=4, device=device
            )[0]
            np.testing.assert_array_equal(val, endcheck)
            assert np.max(abs(baseline - val)) > 0.0001
        assert net.clocks is utc
        print(reg, key, device, "response", np.max(abs(baseline - val)), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "apply"])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    args = cli.parse_args()
    if args.mode == "check":
        for region in args.regions:
            check(region, args.device)
    else:
        manifest = []
        for region in args.regions:
            for name, tag, mode in models(region):
                for s in MEMBERS:
                    manifest.append(apply(region, name, tag, mode, s, args.device))
        if tuple(args.regions) == REGIONS:
            table(BASE / "field_index.csv", pd.DataFrame(manifest))
