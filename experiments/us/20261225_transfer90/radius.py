"""Contrast removing nearby references with a count- and eligibility-matched control."""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from transfer_setup import HERE, REGIONS, YEARS, SEED, sha
from casework import network, prepare, subset, Save, complete, frames
from refit import selection, SEEDS
from second_paths import code as response_code, feature_graph, norm_preds, absolute
from fit_responses import configure, END, load
from forecast import Model
from season import xy
from compare import windows
from switches import member
from verification import save_table

LIMIT = 50.0
MASKS = ("local_gap", "control")
BASES = ("season", "split", "gru")
SHORT = ("aggregate", "fixed", "location", "adaptive")


def algorithms(d):
    return list(dict.fromkeys([*BASES, *["near_" + k for k in (*SHORT, d["near"][1])]]))


def version():
    from originals import code

    return {
        **code(),
        **response_code(),
        "radius": sha(HERE / "radius.py"),
        "plan": sha(HERE / "radius_plan.json"),
    }


def removal_masks(km, eligible, seed):
    """km is query by reference in km. Permutation ranks do not depend on forecasts."""
    eligible = np.asarray(eligible, bool)
    near = km < LIMIT
    assert near.ndim == 2 and near.shape[1] == len(eligible)
    rng = np.random.default_rng(seed)
    random = np.zeros_like(near)
    for stratum in (eligible, ~eligible):
        order = rng.permutation(np.flatnonzero(stratum))
        for i, row in enumerate(near):
            n = int(row[stratum].sum())
            to_remove = np.r_[order[~row[order]], order[row[order]]][:n]
            random[i, to_remove] = True
            assert len(to_remove) == n
    np.testing.assert_array_equal(random.sum(1), near.sum(1))
    np.testing.assert_array_equal(random[:, eligible].sum(1), near[:, eligible].sum(1))
    assert (~near[:, eligible]).sum(1).min() >= 10
    return np.stack([near, random])


def group_mask(mask):
    batches = defaultdict(list)
    for a in range(len(mask)):
        for k, v in enumerate(mask[a]):
            if v.any():
                batches[tuple(np.flatnonzero(v))].append((a, k))
    for discard, which in batches.items():
        keep = np.ones(mask.shape[-1], dtype=bool)
        keep[list(discard)] = False
        ids = sorted(set(k for _, k in which))
        order = {k: i for i, k in enumerate(ids)}
        yield keep, ids, [(a, k, order[k]) for a, k in which]


@lru_cache(maxsize=1)
def weights():
    torch.set_num_threads(1)
    configure(17)
    d = selection()
    p = d["near"][0]
    names = algorithms(d)
    models = {
        k: [load(p, END, k.removeprefix("near_"), s) for s in SEEDS]
        for k in names
        if k not in BASES
    }
    return names, models, Model()


def issue_net(net, names, models, m):
    f = prepare(net)
    x, g = feature_graph(net, f, "cpu")
    a = {
        "season": windows(f["season"])[..., :7],
        "split": m.core(f)[..., :7],
        "gru": member(m, f)[..., :7],
    }
    for tag, nets in models.items():
        normalized = np.mean(norm_preds(tag, nets, x, g), axis=0, dtype="f4")
        a[tag] = absolute(f, normalized)
    values = np.stack([a[k] for k in names], axis=2)
    assert np.isfinite(values).all()
    return values


def masks(case, info, r, q):
    km = cdist(xy(q), xy(r))
    eligible = r.station.isin(info["refs"]).to_numpy()
    seed = SEED + 1000 * REGIONS.index(case.region) + case.year
    mask = removal_masks(km, eligible, seed)
    return km, eligible, mask


def one(c):
    ver = version()
    if complete(c, "radius", ver):
        print(c.path.name, "verified", flush=True)
        return
    t = time.monotonic()
    names, models, m = weights()
    net = network(c)
    z, h, r, q, o, cut = net
    info = c.info()
    km, eligible, mask = masks(c, info, r, q)
    standard = issue_net(net, names, models, m)
    assert standard.shape == (len(o), len(q), len(names), 7)
    gap = 0.0
    for j, k in enumerate(names):
        gap = max(gap, float(np.abs(standard[:, :, j] - c.read(k)[:, :, :7]).max()))
    assert gap < 0.005, (c, gap)
    value = np.stack([standard.copy(), standard.copy()])
    count = 0
    for keep, ids, triples in group_mask(mask):
        count += 1
        v = issue_net(subset(net, keep, ids), names, models, m)
        for a, j, k in triples:
            value[a, :, j] = v[:, k]
    assert np.isfinite(value).all()
    retained = np.where(~mask & eligible[None, None, :], km[None, :, :], np.inf).min(-1)
    assert (retained[0] >= LIMIT).all()
    saver = Save(c, "radius", ver)
    d = dict(
        dropped=mask,
        remaining=retained.astype("f4"),
        eligible=eligible,
        planned=r.station.to_numpy(dtype=str),
        models=np.array(names, dtype=str),
        masks=np.asarray(MASKS, dtype=str),
        pred=value.astype("f4"),
    )
    saver.write("radius.npz", d)
    saver.commit(
        max_unmasked_mm=gap,
        groups=count,
        affected=int((mask[0] & eligible).any(1).sum()),
    )
    print(
        c.path.name,
        count,
        int((mask[0] & eligible).any(1).sum()),
        gap,
        round(time.monotonic() - t, 2),
        flush=True,
    )


def audit(c):
    names, models, m = weights()
    meta = c.info()
    rows = []
    with np.load(c.path / "radius.npz") as d:
        mask = d["dropped"]
        pred = d["pred"]
        assert list(d["models"]) == names
        for a in range(2):
            k = np.argmax((mask[a] & d["eligible"][None]).sum(1))
            keep = ~mask[a, k]
            for i in (0, 147, len(c.orig) - 1):
                net = network(c, i, [k])
                v = issue_net(subset(net, keep), names, models, m)
                gap = np.abs(pred[a, i, k] - v[0, 0])
                assert gap.max() < 0.005
                rows.append(
                    dict(
                        panel=c.key,
                        year=c.year,
                        issue=i,
                        mask=MASKS[a],
                        station=meta["names"][k],
                        values=gap.size,
                        max_mm=gap.max(),
                        mean_mm=gap.mean(),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["issue", "audit"])
    p.add_argument("--workers", type=int, default=2, choices=[1, 2, 3, 4])
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=REGIONS)
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    a = p.parse_args()
    items = frames(a.regions, ["target"], a.years)
    with ProcessPoolExecutor(max_workers=a.workers) as exe:
        rows = list(exe.map(one if a.action == "issue" else audit, items))
    if tuple(a.regions) == REGIONS and tuple(a.years) == YEARS:
        if a.action == "audit":
            save_table(
                pd.DataFrame([row for t in rows for row in t]), "radius_cutoff", HERE
            )
        else:
            from casework import record

            data = []
            for c in items:
                assert complete(c, "radius", version())
                row = record(c, "radius")
                data.append(
                    dict(
                        panel=c.key,
                        year=c.year,
                        max_unmasked_mm=row["max_unmasked_mm"],
                        groups=row["groups"],
                        affected=row["affected"],
                        manifest=sha(c.path / "radius.json"),
                        **{
                            k: v
                            for k, v in row["arrays"]["radius.npz"].items()
                            if k != "fields"
                        },
                    )
                )
            save_table(pd.DataFrame(data), "radius_forecast", HERE)


if __name__ == "__main__":
    main()
