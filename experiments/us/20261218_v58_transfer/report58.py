from pathlib import Path
import numpy as np, pandas as pd, hashlib, sys

here = Path(__file__).resolve().parent
root = Path("artifacts/ground_field_v2")
cache = root / "v58_transfer"
manifest = []


def load(p):
    manifest.append(
        [p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()]
    )
    return np.load(p)


def save(tag, errors, pairs, block):
    rng = np.random.default_rng(58)
    rows = []
    ci = []
    stats = {}
    a = next(iter(errors.values()))
    nt, ns = a.shape[-3:-1]
    assert nt % block == 0
    n = nt // block
    w = rng.multinomial(n, [1 / n] * n, 1000)

    def reduce(x):
        return x.reshape(n, block, -1).sum(1)

    for name, values in errors.items():
        boots = []
        for i, e in enumerate(values):
            assert np.array_equal(np.isfinite(e), np.isfinite(a[0]))
            e = e.astype(float)
            valid = np.isfinite(e)
            mse = np.nansum(e * e, 0) / np.maximum(valid.sum(0), 1)
            h = np.nanmean(np.where(valid.any(0), np.sqrt(mse), np.nan), 0)
            rows.append(
                [name, i, *h, h[1:].mean(), valid.any(0).sum(0).min(), valid.sum()]
            )
            count = w @ reduce(valid)
            boot = np.sqrt(
                (w @ reduce(np.nan_to_num(e) ** 2)) / np.where(count > 0, count, np.nan)
            )
            boots.append(np.nanmean(boot.reshape(1000, ns, 7), 1))
        stats[name] = np.mean(boots, 0)
    df = pd.DataFrame(
        rows,
        columns="arm replicate h0 h1 h2 h3 h4 h5 h6 future stations records".split(),
    )
    for name, ref in pairs:
        diff = stats[name] - stats[ref]
        for h, v in [
            ("h0", diff[:, 0]),
            ("future", diff[:, 1:].mean(1)),
            ("h6", diff[:, 6]),
        ]:
            point = df.groupby("arm")[h].mean()
            ci.append(
                [name, ref, h, point[name] - point[ref], *np.percentile(v, [2.5, 97.5])]
            )
    df.to_csv(here / f"{tag}.csv", index=False)
    print(tag, df.groupby("arm")[["h0", "h1", "future", "h6", "stations"]].mean())
    pd.DataFrame(ci, columns="arm ref lead delta low high".split()).to_csv(
        here / f"{tag}_ci.csv", index=False
    )


def europe():
    src = np.load("artifacts/campaigns/europe_transfer_20261126/cache/data.npz")
    # Use all 1464 valid target times for h0, progressively fewer for later leads.
    val = src["values"][-1464:, src["role"] == "confirm", 0]
    y = np.stack(
        [
            np.pad(val, ((0, 6), (0, 0)), constant_values=np.nan)[i : i + 1464]
            for i in range(7)
        ],
        -1,
    )
    d = {}
    for name in ["blind", "joint", "idw"]:
        paths = (
            [cache / f"eu_{name}_{s}.npy" for s in [17, 42]]
            if name != "idw"
            else [cache / "eu_idw.npy"]
        )
        d[name] = np.stack([load(p) - y for p in paths])
    save("europe", d, [("joint", "blind"), ("joint", "idw"), ("blind", "idw")], 24)


def masks():
    arms = {}
    for name in ["hole", "nohole", "fixed", "rotating"]:
        folder = root / "v40_evolution" if name == "hole" else cache / name
        records = [load(folder / f"blind_{s}/errors.npz") for s in [17, 42]]
        for z in records:
            assert np.array_equal(z["origins"], records[0]["origins"])
            assert list(z["layouts"]) == list(records[0]["layouts"])
        arms[name] = np.stack([z["errors"] for z in records])
    for i, density in enumerate([10, 20, 40]):
        save(
            "mask" + str(density),
            {k: v[:, i::3].reshape(6, 180, 223, 7) for k, v in arms.items()},
            [("hole", "nohole"), ("rotating", "fixed")],
            10,
        )


def compare():
    days = np.arange(366)
    ticks = days * 24 + days % 24
    y = np.load(root / "data_terminal_2020_zeroretrain/test_2020_targets.npy")[:, :, 0][
        ticks[:, None] + np.arange(7)
    ].transpose(0, 2, 1)
    d = {}
    for name in [
        "kriging",
        "patch",
        "stgcn",
        "wave",
        "idw",
        "cnn",
        "base",
        "joint",
        "control",
    ]:
        if name in ["kriging", "patch", "stgcn", "wave"]:
            preds = [load(p) for p in sorted(cache.glob(name + "_*_0.2.npy"))]
        else:
            preds = [
                load(p)["p"]
                for p in sorted((root / "v57_frozen").glob(name + "_*0.2.npz"))
            ]
        assert len(preds) == (3 if name in ["kriging", "idw"] else 6)
        d[name] = np.stack(preds) - y
    save(
        "benchmark",
        d,
        [("control", k) for k in d if k != "control"]
        + [("joint", k) for k in ["wave", "patch", "stgcn"]],
        6,
    )


if __name__ == "__main__":
    for fn in [europe, masks, compare]:
        if len(sys.argv) == 1 or fn.__name__ in sys.argv:
            fn()
    pd.DataFrame(manifest, columns=["file", "sha256"]).to_csv(
        here / "replay.csv", index=False
    )
