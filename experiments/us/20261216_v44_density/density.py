"""Extend grouped reference sampling while preserving all query and hole draws."""

import sys, hashlib, json, csv
from pathlib import Path

here = Path(__file__).resolve().parent
v = here.parent / "20261216_v40_evolution"
sys.path.insert(0, str(v))
import train as tr
from run import geom, groups, sp, gpu, hours, root, orig
from outages import augment, Robust
from observations import batch
import evaluation as ev
import numpy as np, torch as t

out = root / "v44_density"
out.mkdir(exist_ok=True)
fit = np.array(sp["fit"])
units, inv, sizes = np.unique(groups[fit], return_inverse=True, return_counts=True)
inv = inv.ravel()
assert len(fit) == 908 and sizes.max() == 3


def extend():
    result = {}
    for seed in [20261210, 20261211, 20261212]:
        perm = np.random.default_rng(seed).permutation(len(units))
        counts = sizes[perm].cumsum()
        for pct in (10, 20, 40, 60, 80):
            name = f"{seed}_{pct/100}"
            ids = fit[
                np.isin(
                    inv, perm[: 1 + counts.searchsorted(round(len(fit) * pct / 100))]
                )
            ].tolist()
            if pct <= 40:
                assert ids == sp["layouts"][name]
            else:
                result[name] = ids
    return result


extra = extend()


def plan(seed, n, own):
    a = np.load(root / f"refinement_v4_backbone/samples_{seed}.npz")
    ctx, q, issue, hole, hq = [
        a[k][: 2 * n]
        for k in ("context", "query", "issues", "hole_apply", "hole_query")
    ]
    assert (
        issue.min() >= hours[167] and issue.max() + 6 < 429528 and np.isin(q, fit).all()
    )
    assert np.isin(ctx.nonzero()[1], fit).all()
    rng = np.random.default_rng(seed + 44000)
    choice = rng.choice([0, 60, 80], size=2 * n, p=[0.6, 0.2, 0.2])
    xy = geom["train"][:, :2]
    c = np.full((2 * n, 728), fit[0], np.int32)
    mask = np.zeros_like(c, bool)
    stats = []
    loc = np.searchsorted(units, groups[q])
    for i, row in enumerate(ctx):
        selected = row[fit].astype(bool)
        if choice[i]:
            used = np.zeros(len(units), bool)
            used[inv[selected]] = True
            used[loc[i]] = True
            order = rng.permutation(np.flatnonzero(~used))
            need = round(len(fit) * choice[i] / 100) - selected.sum()
            k = sizes[order].cumsum().searchsorted(need) + 1
            add = np.zeros(len(units), bool)
            add[order[:k]] = True
            selected |= add[inv]
        ids = fit[selected]
        before = len(ids)
        pct = choice[i] or min((10, 20, 40), key=lambda p: abs(before - 908 * p / 100))
        assert 0 <= before - round(908 * pct / 100) <= 2
        if hole[i]:
            keep = np.linalg.norm(xy[ids] - xy[q[i, hq[i]]], axis=1) >= 0.1
            if keep.any():
                ids = ids[keep]
        c[i, : len(ids)] = ids
        mask[i, : len(ids)] = True
        stats.append((pct, before, len(ids)))
    for i in range(0, len(c), 128):
        sl = slice(i, i + 128)
        assert not (
            (groups[c[sl, :, None]] == groups[q[sl, None, :]]) & mask[sl, :, None]
        ).any()
    arr = np.array(stats)
    summary = {
        int(k): [int((arr[:, 0] == k).sum()), *arr[arr[:, 0] == k, 1:].mean(0).tolist()]
        for k in np.unique(arr[:, 0])
    }
    if n == 26000:
        (out / f"sampling_{seed}.json").write_text(json.dumps(summary))
    print(seed, summary, flush=True)
    res = [gpu(x.reshape(n, 2, *x.shape[1:])) for x in (c, mask, q, issue)]
    if own:
        gaps = np.random.default_rng(4000 + seed).choice(
            [0, 2, 5, 11, 23, 71, 168],
            size=(n, 2, 64),
            p=[0.6, 0.06, 0.06, 0.06, 0.06, 0.06, 0.1],
        )
        res.append(gpu(gaps))
    return res


def dense(arm, seed, old):
    p = (root / "v40_evolution" if old else out) / f"{arm}_{seed}"
    dest = out / (("original" if old else "mixed") + f"_{arm}_{seed}")
    dest.mkdir(exist_ok=True)
    if (dest / "errors.npz").exists():
        return
    net = (Robust(arm) if arm == "robustphysics" else tr.Memory(arm)).cuda().eval()
    net.load_state_dict(t.load(p / "final.pt", map_location="cpu", weights_only=True))
    sp["layouts"].update(extra)
    ev.layouts = list(extra)
    try:
        e = ev.assess(net, dest)
    finally:
        ev.layouts = tr.layouts
    ref = np.load(p / "errors.npz")
    assert np.array_equal(orig, ref["origins"]) and np.all(
        np.isfinite(e) == np.isfinite(ref["errors"][0])
    )
    np.savez(dest / "tmp.npz", errors=e, origins=orig, layouts=list(extra))
    (dest / "tmp.npz").replace(dest / "errors.npz")
    print(dest.name, [tr.macro(e[j::2])[1:].mean() for j in (0, 1)], flush=True)


if __name__ == "__main__":
    print({k: len(v) for k, v in extra.items()}, flush=True)
    tr.out = out
    original = tr.Memory
    sig = hashlib.sha256(
        Path(__file__).read_bytes() + (v / "outages.py").read_bytes()
    ).hexdigest()
    marker = out / "wrapper.txt"
    if marker.exists():
        assert marker.read_text() == sig
    marker.write_text(sig)
    for arm in ["robustphysics", "blind"]:
        own = arm == "robustphysics"
        for seed in (17, 42):
            tr.Memory = original
            dense(arm, seed, True)
            tr.Memory = Robust if own else original
            tr.batch = augment if own else batch
            if not (out / f"{arm}_{seed}" / "done").exists():
                tr.train(seed, arm, plan(seed, 26000, own))
            tr.Memory = original
            dense(arm, seed, False)
            t.cuda.empty_cache()
