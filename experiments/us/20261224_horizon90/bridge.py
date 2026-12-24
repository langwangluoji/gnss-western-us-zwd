"""Transfer the original hourly network to NGL references before opening any labels."""

import sys
import time

import numpy as np
import pandas as pd
from daily import HERE, LAYOUTS, OUT, dump, sha
from products import FIRST, destinations, properties
from scipy.spatial.distance import cdist
from season import xy
from state import calendar

BRIDGE = OUT / "hourly"
GEO = "sx sy sz slope_e slope_n rough500 dheight coast500".split()
SEEDS = [17, 42]


def hour(day):
    return int(np.datetime64(day, "h").astype(int))


def positions(tag):
    if tag == "sonde":
        return pd.read_csv(HERE / "sonde_sites.csv")
    return properties(tag)


def schedule(tag):
    if tag == "sonde":
        return np.arange(hour("2022-01-01") - 6, hour("2026-01-01"))
    return (
        np.concatenate([calendar(y) * 24 for y in range(2022, 2026)])
        + hour("2000-01-01")
        + 23
    )


def verify_original(model, ev, obs, gpu, root):
    old = ev.orig.copy()
    ev.orig = old[:6]
    ids = LAYOUTS[FIRST]
    pred = ev.infer(model, ids)[0]
    with np.load(root / f"v56_transport/control_17_{FIRST}.npz") as d:
        saved = d["p"][:6]
    np.testing.assert_allclose(pred, saved, rtol=1.0e-5, atol=0.003)
    assert np.array_equal(obs.past336.cpu().numpy(), np.arange(-336, 1))
    ev.orig = old
    return float(np.max(np.abs(pred - saved)))


def main():
    from importlib import import_module

    sys.path.insert(0, str(HERE.parent / "20261224_sonde19"))
    prior = import_module("infer19")
    base = import_module("baseline19")
    ev, obs, gpu, torch = prior.ev, prior.obs, prior.gpu, prior.t
    BRIDGE.mkdir(parents=True, exist_ok=True)
    start = hour("2021-01-01")
    path = destinations("references")[0]
    r = properties("references")
    assert set(r.physical_group).isdisjoint(properties("sealed").physical_group)
    with np.load(path) as src:
        z = src["hourly"].transpose(0, 2, 1).copy().reshape(-1, len(r))
        assert hour("2000-01-01") + int(src["start"]) * 24 == start
        assert np.array_equal(r.station, src["names"])
        assert np.array_equal(
            src["recent"][:, :, 0], src["hourly"][:, :, -1], equal_nan=True
        )
    assert len(z) == hour("2026-01-01") - start
    g = r[GEO].to_numpy("f4")
    np.testing.assert_array_equal(g, obs.g.cpu().numpy()[LAYOUTS[FIRST]])
    nets = {}
    manifest = dict(source=sha(path), trained="2016-2018 CAS", seeds={}, files=[])
    for seed in SEEDS:
        model, digest = prior.load("control", seed)
        if seed == 17:
            manifest["replay_max_mm"] = verify_original(model, ev, obs, gpu, prior.root)
            print("original prediction check", manifest["replay_max_mm"], flush=True)
        nets[seed] = model
        manifest["seeds"][str(seed)] = digest
    # Only the NGL reference matrix is indexed in the new inference calls.
    ev.hours = np.arange(start, start + len(z))
    obs.z = gpu(z).float()
    obs.g = gpu(g).float()
    for tag in ("sealed", "transfer", "sonde"):
        q = positions(tag)
        assert set(q.station).isdisjoint(r.station)
        u = q[GEO].to_numpy("f4")
        ids = np.flatnonzero(cdist(xy(r), xy(q)).min(1) >= (2 if tag == "sonde" else 0))
        ts = schedule(tag)
        obs.d = gpu(u).float()
        assert ts[0] - 336 >= start and ts[-1] - start < len(z)
        # Verify the imported history routine reads exactly each trailing 337-hour slice.
        ticks = ts[[0, len(ts) // 2, -1]]
        loc = ticks - start
        x = obs.read_history(gpu(loc[:, None, None]), gpu(ids[:, None])).cpu().numpy()
        expected = np.stack([z[i - 336 : i + 1, ids].T for i in loc])
        np.testing.assert_array_equal(x, expected)
        print(tag, len(ts), len(ids), len(q), flush=True)
        t0 = time.monotonic()
        for label in [*SEEDS, "krige"]:
            dest = BRIDGE / f"{tag}_{label}.npz"
            if label == "krige":
                p, near = base.krige(
                    g[ids].astype(float), u.astype(float), z[ts - start][:, ids]
                )
                pred = p.astype("f4")
            else:
                rows = []
                for jj in range(0, len(ts), 1800):
                    tt = ts[jj : jj + 1800]
                    ev.orig = np.pad(tt, (0, (-len(tt)) % 6), mode="edge")
                    rows.append(ev.infer(nets[label], ids)[0][: len(tt)])
                    if jj and jj % 9000 == 0:
                        print(label, jj, round(time.monotonic() - t0, 1), flush=True)
                pred = np.concatenate(rows, 0)
                assert pred.shape == (len(ts), len(q), 7) and np.isfinite(pred).all()
            np.savez(
                dest, p=pred, origins=ts, ids=ids, names=q.station.to_numpy(dtype=str)
            )
            manifest["files"].append(
                dict(
                    path=dest.name,
                    sha256=sha(dest),
                    origins=len(ts),
                    nref=len(ids),
                    targets=len(q),
                    missing=int(np.isnan(pred).sum()),
                )
            )
            print(
                dest.name,
                round(time.monotonic() - t0, 1),
                manifest["files"][-1]["missing"],
                flush=True,
            )
        torch.cuda.empty_cache()
    dump(manifest, HERE / "hourly_archive.json")


if __name__ == "__main__":
    main()
