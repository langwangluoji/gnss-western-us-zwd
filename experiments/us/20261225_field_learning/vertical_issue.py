"""Issue full-precision finite-height responses at previously studied sounding sites.

This program reads no thermodynamic profiles or evaluation ZWD. The fresh
150-site observations are isolated in a separate directory.
"""

import argparse
from time import monotonic
import numpy as np
import pandas as pd

from domain import GF, H, HIST, US, HERE, STORE, WORK, GEO, digest, read, dump, utc

OLD = US / "20261224_sonde19"
LOCAL = GF / "sonde19"
HOME = STORE / "vertical/issued"
TAGS = ("111", "110", "full_raw", "continued", "column_fixed", "column_adaptive")
LEVELS = (0, 100, 500, 1000)
SEEDS = (17, 42)
LAYOUTS = tuple(read(OLD / "protocol.json")["layouts"])


def queries(q):
    raised = []
    for h in LEVELS:
        block = q.astype(np.float64).copy()
        block[:, 2] += h / 3000.0
        block[:, 6] += h / 1000.0
        np.testing.assert_allclose(
            block[:, 2] * 3000 - block[:, 6] * 1000,
            q[:, 2].astype(float) * 3000 - q[:, 6].astype(float) * 1000,
            atol=1.0e-10,
            rtol=1.0e-12,
        )
        raised.append(block)
    return np.concatenate(raised).astype("f4")


def source2019():
    base = GF / "data_v1"
    cfg = read(GF / "tongji_v3/formal_01/contract.json")
    src = read(OLD / "provenance.json")["sha256"]
    for file in (
        LOCAL / "query.npz",
        LOCAL / "sites.csv",
        base / "train.npy",
        base / "geometry.npz",
        base / "hours.npy",
    ):
        from pathlib import Path

        assert digest(file) == src[file.relative_to(Path.cwd()).as_posix()]
    with np.load(LOCAL / "query.npz") as grid:
        q = queries(grid["q"])
        ts = grid["ticks"]
    assert (
        len(ts) == 858
        and ts.min() >= utc("2019-01-01")
        and ts.max() < utc("2020-01-01")
    )
    first = int(np.load(base / "hours.npy")[0])
    features = np.load(base / "geometry.npz")["train"]
    data = np.load(base / "train.npy", mmap_mode="r")[:, :, 0]
    st = pd.read_csv(LOCAL / "sites.csv").site.to_numpy(str)
    for layout in LAYOUTS:
        ids = cfg["split"]["layouts"][layout]
        assert set(ids) <= set(cfg["split"]["fit"])
        yield (
            layout,
            dict(
                g=features[ids],
                q=q,
                z=data[:, ids],
                start=first,
                ts=ts,
                sites=st,
                ids=np.asarray(ids),
            ),
        )


def recent():
    from products import properties

    meta = read(H / "hourly_archive.json")
    path = HIST / "series/references.npz"
    assert digest(path) == meta["source"]
    check = HIST / "hourly/sonde_17.npz"
    assert digest(check) == next(
        v["sha256"] for v in meta["files"] if v["path"] == check.name
    )
    qdf = pd.read_csv(H / "sonde_sites.csv")
    ref = properties("references")
    with np.load(check) as archive:
        ids = archive["ids"]
        np.testing.assert_array_equal(qdf.station.to_numpy(str), archive["names"])
    assert len(ids) == 179
    with np.load(path) as f:
        np.testing.assert_array_equal(ref.station.to_numpy(str), f["names"])
        z = f["hourly"].transpose(0, 2, 1).reshape(-1, len(ref))
        start = int(f["start"]) * 24 + utc("2000-01-01")
    q = queries(qdf[GEO].to_numpy("f4"))
    g = ref[GEO].to_numpy("f4")[ids]
    days = np.arange(utc("2022-01-01"), utc("2026-01-01"), 24)
    times = (days[:, None] + np.array([0, 11, 12, 23])).ravel()
    assert (
        times[0] - 336 >= start
        and len(times) == 5844
        and times[-1] + 1 == start + len(z)
    )
    yield (
        "ngl",
        dict(
            g=g,
            q=q,
            z=z[:, ids],
            start=start,
            ts=times,
            sites=qdf.station.to_numpy(str),
            ids=ids,
        ),
    )


def calibration_krige(sample):
    from geostatistics import spatial_inputs, kriging

    g, q = sample["g"].astype(float), sample["q"].astype(float)
    v = sample["z"][sample["ts"] - int(sample["start"])].astype(float)
    cov, dx, _, lift = spatial_inputs(g, q)
    # Every height shares the exact same horizontal kriging system.
    count = len(sample["sites"])
    a = dx[:count]
    out = np.full((len(v), len(q)), np.nan)
    patterns, idx = np.unique(np.isfinite(v), axis=0, return_inverse=True)
    for k, m in enumerate(patterns):
        if m.sum() < 24:
            continue
        i = np.flatnonzero(idx.ravel() == k)
        ids, w = kriging(cov, a, m)
        ids, w = np.tile(ids, (4, 1)), np.tile(w, (4, 1))
        scale = np.take_along_axis(lift, ids, axis=1)
        out[i] = (v[i][:, ids] * (scale * w)).sum(2)
    return out


def bind(layout, name, seed, sample, p):
    """At the ground, verify the new geometry against archived outputs."""
    if name not in ("111", "continued", "kriging"):
        return {}
    if layout == "ngl":
        if name == "111":
            return {}
        path = (
            HIST
            / "hourly"
            / ("sonde_krige.npz" if name == "kriging" else f"sonde_{seed}.npz")
        )
        when = "origins"
    else:
        label = {
            "111": f"joint_{seed}",
            "continued": f"control_{seed}",
            "kriging": "kriging",
        }[name]
        path = LOCAL / f"{label}_{layout}.npz"
        when = "times"
    with np.load(path) as base:
        row = np.searchsorted(base[when], sample["ts"])
        np.testing.assert_array_equal(base[when][row], sample["ts"])
        ref = base["p"][row]
        if ref.ndim == 3:
            ref = ref[..., 0]
        np.testing.assert_array_equal(np.isfinite(p[:, :, 0]), np.isfinite(ref))
        difference = np.abs(ref - p[:, :, 0])
    summary = np.nanquantile(difference, [0.50, 0.95, 0.999, 1.0])
    assert summary[2] < 0.15 and summary[3] < 0.8, summary
    return dict(archive=digest(path), ground_abs_diff_mm=summary.tolist())


def save_forecast(layout, sample, name, seed, weights, result):
    dest = HOME / f"{layout}_{name}_{seed}.npz"
    shape = (len(sample["ts"]), len(LEVELS), len(sample["sites"]))
    p = result.reshape(shape).transpose(0, 2, 1)
    if name != "kriging":
        assert np.isfinite(p).all()
    if name.startswith("column_"):
        assert np.all(np.diff(p, axis=2) <= 0.001)
    check = bind(layout, name, seed, sample, p)
    if not dest.exists():
        np.savez(dest, p=p, ts=sample["ts"], sites=sample["sites"], ids=sample["ids"])
    with np.load(dest) as f:
        np.testing.assert_array_equal(f["p"], p)
    dump(
        dest.with_suffix(".json"),
        dict(
            layout=layout,
            model=name,
            seed=seed,
            weights=weights,
            code=digest(HERE / "vertical_issue.py"),
            plan=digest(HERE / "vertical_plan.json"),
            predict=digest(HERE / "predict.py"),
            core=digest(WORK / "core/wet_field.py"),
            levels=LEVELS,
            shape=list(p.shape),
            data=digest(dest),
            **check,
        ),
    )
    print(layout, name, seed, check.get("ground_abs_diff_mm"), flush=True)


def main(args):
    samples = dict([*source2019(), *recent()])
    if args.check:
        for layout, pack in samples.items():
            print(
                layout, pack["ts"].shape, pack["q"].shape, pack["z"].shape, flush=True
            )
        return
    HOME.mkdir(exist_ok=True, parents=True)
    if args.kriging:
        for layout, pack in samples.items():
            save_forecast(layout, pack, "kriging", 0, "", calibration_krige(pack))
        return
    import torch as t
    from predict import load, infer
    from column_issue import load_column

    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.set_float32_matmul_precision("highest")
    for name in args.tags:
        for seed in args.seeds:
            model, weights = (load_column if name.startswith("column_") else load)(
                name, seed
            )
            for layout, pack in samples.items():
                record = HOME / f"{layout}_{name}_{seed}.json"
                if record.exists():
                    saved = read(record)
                    assert saved["code"] == digest(HERE / "vertical_issue.py")
                    assert (
                        saved["data"] == digest(record.with_suffix(".npz"))
                        and saved["weights"] == weights
                    )
                    continue
                tic = monotonic()
                p = infer(model, name, pack, bsize=6)[0]
                save_forecast(layout, pack, name, seed, weights, p[..., 0])
                print("duration", round(monotonic() - tic, 2), flush=True)
            del model
            t.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--kriging", action="store_true")
    parser.add_argument("--tags", nargs="+", choices=TAGS, default=list(TAGS))
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    main(parser.parse_args())
