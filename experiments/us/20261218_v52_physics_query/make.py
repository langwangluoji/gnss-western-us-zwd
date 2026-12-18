"""Causal station-to-query interpolation, no target observations in tokens."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_v51_integrated"))
from records import (
    geometry,
    geo,
    layout,
    cal,
    groups,
    fit,
    train,
    t0,
    archive,
    sha,
    root,
    cfg,
    np,
    pd,
)
import torch as t

t.set_num_threads(3)
out = root / "v52_query"
out.mkdir(exist_ok=True)
angles = np.arange(8) * np.pi / 4
vel = np.vstack([[0, 0], np.c_[np.cos(angles), np.sin(angles)] * 40])
keys = sorted(archive.loc[17].index)
assert len(keys) == 15


def source(key, seed, fitting):
    path = root / "v49_memory/archive" / f"{seed}_{key}_{int(fitting)}.npz"
    assert sha(path) == archive.loc[(seed, key), "fit_sha" if fitting else "dev_sha"]
    return np.load(path)


def positions(q):
    return (
        q[:, None, None, :2]
        - np.arange(13)[None, :, None, None] * vel[None, None, :, :]
    )


@t.inference_mode()
def interpolate(q, r, z):
    # [issue,lag,station] at t,t-3,t-6,t-9. No future input.
    dev = "cuda"
    pos = t.tensor(positions(q), device=dev, dtype=t.float32)
    g = t.tensor(r, device=dev, dtype=t.float32)
    dz = t.tensor(q[:, 2], device=dev, dtype=t.float32)[:, None] - g[:, 2]
    d = t.cdist(pos.flatten(0, 2), g[:, :2]).reshape(len(q), 13, 9, -1)
    dist, idx = (d.square() + (dz[:, None, None, :] * 0.05) ** 2).topk(
        6, dim=-1, largest=False
    )
    w = (1 + dist / (40**2)) ** -1.5
    height = dz[t.arange(len(q), device=dev)[:, None, None, None], idx]
    scale = (-height / 2200).clamp(-0.8, 0.8).exp()
    blocks = []
    for a in t.as_tensor(z, device=dev, dtype=t.float32).split(10):
        now = a[:, :3, idx]
        past = a[:, 1:, idx]
        ok = now.isfinite()
        avail = w * ok
        total = avail.sum(-1)
        value = now.nan_to_num() * scale
        level = (value * avail).sum(-1) / total.clamp_min(1e-8)
        var = ((value - level[..., None]).square() * avail).sum(-1) / total.clamp_min(
            1e-8
        )
        common = avail * past.isfinite()
        norm = common.sum(-1)
        change = ((value - past.nan_to_num() * scale) * common).sum(
            -1
        ) / norm.clamp_min(1e-8)
        tokens = t.stack(
            [
                ((level - 80) / 45) * (total > 0),
                change / 15,
                var.sqrt() / 15,
                total.log1p(),
                norm.log1p(),
            ],
            -1,
        )
        blocks.append(tokens.permute(0, 2, 3, 4, 1, 5).half().cpu().numpy())
    return np.concatenate(blocks)


def build():
    rows = []
    for fitting in [True, False]:
        for key in keys:
            ids = layout(int(key.split("_")[0]), int(key[-1]))
            assert set(ids) <= set(fit) and not set(groups[ids]) & set(groups[cal])
            q = geometry(geo["train"][cal] if fitting else geo["dev"])
            r = geometry(geo["train"][ids])
            ends = source(key, 17, fitting)["ends"]
            np.testing.assert_array_equal(ends, source(key, 42, fitting)["ends"])
            if fitting:
                assert ends.max() + 6 < 429528 and ends.min() >= t0 + 9
            else:
                np.testing.assert_array_equal(ends, cfg["origins"])
                assert ends.max() + 6 < 438288
            z = train[
                ends[:, None, None] - t0 - np.array([0, 3, 6, 9])[None, :, None], ids, 0
            ]
            arr = interpolate(q, r, z)
            assert np.isfinite(arr).all()
            p = out / f"grid_{key}_{int(fitting)}.npy"
            np.save(p, arr)
            rows.append(
                [p.name, sha(p), len(ends), len(ids), len(q), ends.min(), ends.max()]
            )
            print(p.name, arr.shape, flush=True)
    pd.DataFrame(
        rows, columns="file sha issues refs targets first last".split()
    ).to_csv(here / "grids.csv", index=False)


if __name__ == "__main__":
    build()
