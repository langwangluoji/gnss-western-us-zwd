"""Paired local directional evidence, 2019 history only, no query labels."""

import json
import sys

import numpy as np
import pandas as pd
import torch as t

from world import HERE, OUT, sha, write_json
from motion import evidence

FIELD = HERE.parent / "20261225_field_learning"
sys.path.insert(0, str(FIELD))
from resampling import Blocks  # noqa:E402

ARCHIVE = OUT.parent
DATA = ARCHIVE / "data_v1"
CONTRACT = ARCHIVE / "tongji_v3/formal_01/contract.json"
TIME = ARCHIVE / "field_learning/fit/111_17/errors.npz"
DEST = HERE / "reference"


def input_data():
    with np.load(TIME) as z:
        ts, keys = z["origins"], z["layouts"]
    split = json.loads(CONTRACT.read_bytes())["split"]
    ts = ts.astype(int)
    assert (
        ts.shape == (180,)
        and np.all(np.diff(ts) > 0)
        and 429528 <= ts.min() <= ts.max() < 438288
    )
    ids = {
        str(k): np.sort(split["layouts"][k])
        for k in keys
        if len(split["layouts"][k]) == 182
    }
    assert len(ids) == 3 and all(np.isin(x, split["fit"]).all() for x in ids.values())
    with np.load(DATA / "geometry.npz") as g:
        geo, groups, q = g["train"], g["train_groups"], g["dev"]
    assert len(q) == 223 and len(np.unique(groups[split["fit"]])) == 891
    start = np.load(DATA / "hours.npy", mmap_mode="r")[0]
    train = np.load(DATA / "train.npy", mmap_mode="r")
    return ts, ids, geo, groups, q, train, start


def indices(x, xy, groups, q):
    age = np.where(np.isfinite(x).any(1), np.isfinite(x[:, ::-1]).argmax(1), 13)
    ix = np.argsort(age, kind="stable")
    _, first = np.unique(groups[ix], return_index=True)
    valid = ix[first]
    valid = valid[age[valid] < 13]
    if len(valid) < 32:
        return None
    ds = ((xy[valid][None] - q[:, None]) ** 2).sum(-1)
    sel = valid[np.argsort(ds, axis=1, kind="stable")[:, :32]]
    assert (np.diff(np.sort(groups[sel], axis=1), axis=1) > 0).all()
    return sel


def compute(x, xy, sel, check=False):
    # Axis order is split (interleaved/inner vs outer), half, query, axis, lag.
    slices = np.stack([sel[:, ::2], sel[:, 1::2], sel[:, :16], sel[:, 16:]]).reshape(
        2, 2, len(sel), 16
    )
    raw = t.tensor(x[slices], dtype=t.float64)
    pos = t.tensor(xy[slices], dtype=t.float64)
    e = evidence(raw, pos)
    if check:
        t.testing.assert_close(
            e, -evidence(raw.flip(-1), pos), atol=1.0e-10, rtol=1.0e-10
        )
    return e.numpy()


def collect(ts, ids, geo, groups, q, train, start):
    shape = (2, 2, len(ids), len(ts), len(q), 2, 3)
    a, b = np.full(shape, np.nan), np.full(shape, np.nan)
    for j, cols in enumerate(ids.values()):
        xy = geo[cols, :2].astype(float) * 1000
        target = q[:, :2].astype(float) * 1000
        ix = ts[:, None, None] - int(start) + np.arange(-12, 1)
        assert ix.min() >= 0
        raw = train[ix, cols[:, None], 0]
        for i, x in enumerate(raw):
            sel = indices(x, xy, groups[cols], target)
            if sel is None:
                continue
            a[:, :, j, i] = compute(x, xy, sel, True)
            med = np.nanmedian(x, axis=0)
            b[:, :, j, i] = compute(x - med, xy, sel)
    return a, b


def rotate(months):
    perm = np.empty(len(months), int)
    for m in np.unique(months):
        ids = np.flatnonzero(months == m)
        assert len(ids) > 1
        perm[ids] = np.roll(ids, len(ids) // 2)
    assert not np.any(perm == np.arange(len(perm)))
    return perm


def score(a, b):
    both = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    x, y = a[both], b[both]
    ab = (x * y).sum(-1)
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    ok = denom > 0
    return dict(
        n=len(ab),
        rho=ab.sum() / (np.linalg.norm(x) * np.linalg.norm(y)),
        cosine=np.mean(ab[ok] / denom[ok]),
        nonzero=int(ok.sum()),
        norm_a=np.linalg.norm(x, axis=-1).mean(),
        norm_b=np.linalg.norm(y, axis=-1).mean(),
    )


def bootstrap(a, b, block):
    both = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)

    def draws(x):
        wx = np.zeros((len(block.time), len(block.space)))
        value = np.where(both, x.sum(-1), 0.0).sum(0)
        np.add.at(wx, (block.t[:, None], block.s[None]), value)
        return ((block.B @ wx) * block.A).sum(1)

    return draws(a * b) / np.sqrt(draws(a * a) * draws(b * b))


def agreement(a, b):
    d = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.divide((a * b).sum(-1), d, out=np.zeros_like(d), where=d > 0)
    return np.where(cos >= 0.5, 1, np.where(cos <= -0.5, -1, 0)).astype("i1")


def analyze(ts, ids, q, raw, med):
    m = ts.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    season = (m % 12) // 3
    perm = rotate(m)
    blocks = Blocks(ts, q)
    relief = np.digitize(q[:, 5] * 500, [100, 300])
    rows, draws = [], []
    subsets = {"all": (...,)}
    subsets.update({k: (i,) for i, k in enumerate(ids)})
    subsets.update(
        {
            k: (slice(None), season == i)
            for i, k in enumerate(("DJF", "MAM", "JJA", "SON"))
        }
    )
    subsets.update(
        {f"relief_{j}": (slice(None), slice(None), relief == j) for j in range(3)}
    )
    for measure, fields in (("raw", raw), ("median_removed", med)):
        for split, values in zip(("interleaved", "inner_outer"), fields):
            for d in ("pooled", 1, 3, 6):
                score0 = (
                    values.sum(-1) if d == "pooled" else values[..., (1, 3, 6).index(d)]
                )
                a, b = np.tanh(np.log(2.0) * score0)
                cut = b[:, perm]
                if measure == "raw" and split == "interleaved" and d == "pooled":
                    np.save(
                        OUT / "ref_agreement.npy", agreement(a, b), allow_pickle=False
                    )
                tag = dict(measure=measure, split=split, lag=d)
                for key, w in subsets.items():
                    s = score(a[w], b[w])
                    v = score(a[w], cut[w])
                    rows.append(
                        dict(
                            **tag,
                            subset=key,
                            **s,
                            rotated=v["rho"],
                            gap=s["rho"] - v["rho"],
                        )
                    )
                if d == "pooled":
                    same = bootstrap(a, b, blocks)
                    rot = bootstrap(a, cut, blocks)
                    for label, result in (
                        ("same", same),
                        ("rotated", rot),
                        ("gap", same - rot),
                    ):
                        np.testing.assert_allclose(
                            result[0],
                            rows[-len(subsets)][{"same": "rho"}.get(label, label)],
                            atol=1e-11,
                        )
                        lo, hi = np.quantile(result[1:], [0.025, 0.975])
                        draws.append(
                            dict(**tag, metric=label, estimate=result[0], lo=lo, hi=hi)
                        )
    return pd.DataFrame(rows), pd.DataFrame(draws), blocks.records()


def main():
    t.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    ts, ids, geo, groups, q, train, start = input_data()
    fields = collect(ts, ids, geo, groups, q, train, start)
    rows, ci, blocks = analyze(ts, ids, q, *fields)
    for name, df in (("consistency", rows), ("intervals", ci)):
        df.to_csv(DEST / f"{name}.csv", index=False, float_format="%.12g")
    meta = dict(
        panel="2019 exposed reference history; query geometry only",
        layouts=list(ids),
        blocks=blocks,
        source={
            k: sha(HERE / k)
            for k in ("reference_design.json", "split_reference.py", "motion.py")
        },
        inputs={
            p.name: sha(p)
            for p in (
                CONTRACT,
                DATA / "train.npy",
                DATA / "geometry.npz",
                DATA / "hours.npy",
                TIME,
            )
        },
        agreement=sha(OUT / "ref_agreement.npy"),
        tables={n: sha(DEST / n) for n in ("consistency.csv", "intervals.csv")},
    )
    write_json(DEST / "manifest.json", meta)
    print(ci.to_string(index=False))


if __name__ == "__main__":
    main()
