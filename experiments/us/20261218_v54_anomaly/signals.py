"""Causal multiscale reference contrasts for the v4.8 replay."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v51_integrated"))
from records import (
    root,
    archive,
    sha,
    train,
    t0,
    np,
    pd,
    geometry,
    geo,
    layout,
    cal,
    cfg,
    fit,
    groups,
    cdist,
)

out = root / "v54_anomaly"
out.mkdir(exist_ok=True)
audit = pd.read_csv(here.parent / "20261218_zwd_diagnostics/audit.csv").set_index(
    ["seed", "layout", "fit"]
)
keys = sorted(archive.loc[17].index)
split = 420768


def signals(ids, ends, q):
    r = geometry(geo["train"][ids])
    tick = ends - t0
    assert tick.min() >= 24
    z = train[tick[:, None, None] - np.arange(25)[None, :, None], ids, 0].astype(float)
    c = z[:, 0]
    past = z[:, 1:]
    count = np.isfinite(past).sum(1)
    anomaly = c - np.nansum(past, 1) / np.where(count >= 12, count, np.nan)
    # Projection onto target elevation uses only a fixed scale height.
    values = [c, anomaly, *[c - z[:, i] for i in (1, 3, 6)]]
    xy = (
        q[:, None, :2]
        + np.array(
            [
                [0, 0],
                [-60, 0],
                [60, 0],
                [-120, 0],
                [120, 0],
                [-240, 0],
                [240, 0],
                [0, -120],
                [0, 120],
            ]
        )[None]
    )
    dist = cdist(xy.reshape(-1, 2), r[:, :2]).reshape(len(q), 9, -1)
    dz = r[None, :, 2] - q[:, None, 2]

    def matrix(d, radius):
        return np.exp(-0.5 * (d / radius) ** 2 - np.abs(dz[:, None]) / 1000) * (
            d <= radius * 3
        )

    w = np.concatenate([matrix(dist, 65), matrix(dist[:, :1], 160)], 1)
    h = np.exp(np.clip(dz / 2200, -0.9, 0.9))
    M = w.reshape(-1, len(ids)).T.copy()
    H = (w * h[:, None]).reshape(-1, len(ids)).T.copy()
    maps = []
    for a in values:
        den = np.isfinite(a) @ M
        val = (np.nan_to_num(a) @ H) / den.clip(1e-12)
        shape = (len(tick), len(q), 10)
        local = val.reshape(shape)[:, :, :1]
        ok = den.reshape(shape) > 1e-6
        # Three west/east pairs, north/south and a local minus regional contrast.
        diff = (val.reshape(shape)[:, :, 1:] - local) * (ok[:, :, 1:] & ok[:, :, :1])
        maps.append(np.concatenate([local * ok[:, :, :1], diff], axis=-1))
    return np.stack(maps, axis=-2).astype("f")


def extract(dev=False):
    rows = []
    for key in keys:
        ids = layout(int(key.split("_")[0]), int(key[-1]))
        assert set(ids) <= set(fit) and not set(groups[ids]) & set(groups[cal])
        q = geometry(geo["dev"] if dev else geo["train"][cal])
        for seed in (17, 42):
            name = f"{seed}_{key}_{int(not dev)}.npz"
            src = root / "v49_memory/archive" / name
            inv = root / "zwd_diagnostics" / name
            a = audit.loc[(seed, key, int(not dev))]
            assert sha(src) == a.archive_sha and sha(inv) == a.innovations_sha
            with np.load(src) as rec, np.load(inv) as inn:
                ends = rec["ends"]
                np.testing.assert_array_equal(ends, inn["ends"])
                if dev:
                    np.testing.assert_array_equal(ends, cfg["origins"])
                    assert ends.min() >= 429528 and ends.max() + 6 < 438288
                else:
                    assert ends.max() + 6 < 429528
                if seed == 17:
                    maps = signals(ids, ends, q)
                    first = ends
                    np.save(out / f"maps_{key}_{int(dev)}.npy", maps)
                np.testing.assert_array_equal(first, ends)
                x = rec["data"][:, :, 0, :14]
                u = inn["u"]
                assert (
                    np.isfinite(x).all()
                    and np.isfinite(u).all()
                    and np.isfinite(maps).all()
                )
                path = out / name
                np.savez(path, x=x, u=u, e=rec["errors"], ends=ends)
                rows.append(
                    [
                        name,
                        a.archive_sha,
                        a.innovations_sha,
                        sha(path),
                        sha(out / f"maps_{key}_{int(dev)}.npy"),
                    ]
                )
        print(key, flush=True)
    pd.DataFrame(rows, columns="file prior innovation record maps".split()).to_csv(
        here / ("dev_sources.csv" if dev else "fit_sources.csv"), index=False
    )


def read(seed, key, part):
    dev = part == "dev"
    name = f"{seed}_{key}_{int(not dev)}.npz"
    hashes = (
        pd.read_csv(here / ("dev_sources.csv" if dev else "fit_sources.csv"))
        .set_index("file")
        .loc[name]
    )
    path = out / name
    m = out / f"maps_{key}_{int(dev)}.npy"
    assert sha(path) == hashes.record and sha(m) == hashes.maps
    with np.load(path) as z:
        times = z["ends"]
        mask = {
            "early": times + 6 < split,
            "late": times >= split,
            "dev": times >= 429528,
            "all": times + 6 < 429528,
        }[part]
        x, u, e = [z[k][mask] for k in ("x", "u", "e")]
    return x, u, np.load(m)[mask], e


if __name__ == "__main__":
    extract("--dev" in sys.argv)
