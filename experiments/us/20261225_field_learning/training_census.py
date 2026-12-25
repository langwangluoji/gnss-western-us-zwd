"""Audit the two saved sampling streams and 2019 observation support on CPU.

Count repeated training labels explicitly. Read no additional-site outcomes.
"""

import numpy as np
import pandas as pd
from domain import HERE, GF, US, ROOT, digest, read, table, dump, utc

DATA = GF / "data_v1"
BASE = GF / "tongji_v3/formal_01"
PRE = GF / "refinement_v4_backbone"
PATHS = [
    DATA / v for v in ("train.npy", "dev.npy", "geometry.npz", "split.csv", "hours.npy")
]
PATHS += [
    BASE / "contract.json",
    US / "20261215_v37_dynamics/run.py",
    US / "20261216_v40_evolution/observations.py",
    US / "20261217_v48_joint/joint.py",
    HERE / "training_census.py",
]
PATHS += [PRE / f"samples_{s}.npz" for s in (17, 42)]


def apply(c, q, where, hole, xy):
    """Simulate the exclusion in the GPU feed without cutting the graph in advance."""
    kept = c.copy()
    i = np.flatnonzero(hole)
    if len(i):
        y = xy[q[i, where[i]]]
        idx, ids = np.nonzero(c[i])
        allowed = np.linalg.norm(xy[ids] - y[idx], axis=1) >= 0.1
        force = np.bincount(idx, weights=allowed.astype(int), minlength=len(i)) == 0
        kept[i[idx], ids] = allowed | force[idx]
    return kept


def report(row):
    return [int(a) for a in (np.min(row), np.median(row), np.max(row))]


def survey(seed, train, g, groups, fit, hours):
    ok = np.isfinite(train)
    assert np.isfinite(train[ok]).all()
    elapsed = hours[0]
    with np.load(PRE / f"samples_{seed}.npz") as x:
        c, q, i, hole, where = (
            x[k] for k in ("context", "query", "issues", "hole_apply", "hole_query")
        )
    assert c.shape == (80000, len(groups)) and q.shape == (80000, 64)
    assert i.min() >= hours[167] and i.max() + 6 < utc("2019-01-01")
    assert np.isin(q, fit).all() and np.isin(np.flatnonzero(c.any(0)), fit).all()
    _, gr = np.unique(groups, return_inverse=True)
    ledger = np.zeros(ok.shape, dtype=np.int16)
    valid = np.zeros((len(i), 7), np.int64)
    retained = np.zeros(len(i), np.int32)
    current = np.zeros_like(retained)
    represented = np.zeros_like(retained)
    source = c.sum(1)
    records = []
    for start in range(0, len(i), 400):
        idx = slice(start, start + 400)
        pos = i[idx] - elapsed
        origin = np.arange(len(pos))
        at = q[idx]
        visible = apply(c[idx], at, where[idx], hole[idx], g[:, :2])
        # A masked duplicate can never act as a source.
        used = np.zeros((len(pos), gr.max() + 1), bool)
        u, v = np.where(c[idx])
        used[u, gr[v]] = True
        assert not np.any(used[origin[:, None], gr[at]])
        assert not (visible & ~c[idx]).any()
        represented[idx] = used.sum(1)
        retained[idx] = visible.sum(1)
        current[idx] = (visible & ok[pos]).sum(1)
        target = np.broadcast_to(at[:, :, None], (len(at), 64, 7))
        th = pos[:, None, None] + np.arange(7)
        finite = ok[th, target]
        valid[idx] = finite.sum(1)
        np.add.at(ledger, (th, target), finite.astype("i2"))
        n = start + len(pos)
        if n in (52000, 80000):
            total = int(valid[:n].sum())
            mult = ledger[ledger > 0]
            assert total == ledger.sum() and not (ledger < 0).any()
            records.append(
                dict(
                    seed=seed,
                    steps=n // 2,
                    draws=n,
                    unique_issues=len(np.unique(i[:n])),
                    first=int(i[:n].min()),
                    last=int(i[:n].max() + 6),
                    short_history=int((i[:n] < elapsed + 336).sum()),
                    query_codes=len(np.unique(q[:n])),
                    occurrences=n * 64,
                    reference_codes=int(c[:n].any(0).sum()),
                    query_groups=len(np.unique(groups[q[:n]])),
                    ref_groups=len(np.unique(groups[c[:n].any(0)])),
                    min_slots=source[:n].min(),
                    max_slots=source[:n].max(),
                    holes=hole[:n].sum(),
                    changed=np.sum(retained[:n] != source[:n]),
                    removed=int(np.sum(source[:n] - retained[:n])),
                    reports_min=current[:n].min(),
                    reports_median=np.median(current[:n]),
                    reports_max=current[:n].max(),
                    under24=int(np.sum(current[:n] < 24)),
                    no_current=int(np.sum(current[:n] == 0)),
                    less64=int(np.sum(current[:n] < 64)),
                    no_current_label=int(np.sum(valid[:n, 0] == 0)),
                    valid_current=int(valid[:n, 0].sum()),
                    valid=total,
                    possible=n * 64 * 7,
                    distinct_pairs=len(mult),
                    reuse=total / len(mult),
                    max_reuse=mult.max(),
                    max_collocated_slots=(source[:n] - represented[:n]).max(),
                )
            )
    return records


def run():
    files = {x.relative_to(ROOT).as_posix(): digest(x) for x in PATHS}
    cfg = read(BASE / "contract.json")
    fit = np.array(cfg["split"]["fit"])
    geom = np.load(DATA / "geometry.npz")
    g = geom["train"]
    tr = geom["train_ids"]
    groups = geom["train_groups"]
    df = pd.read_csv(DATA / "split.csv", dtype={"station": str})
    dev = df[df.role.eq("dev")].reset_index(drop=True)
    np.testing.assert_array_equal(dev.station, geom["dev_ids"])
    np.testing.assert_array_equal(tr, df[df.role.eq("train")].station)
    assert len(fit) == 908 and len(set(groups[fit])) == 891
    assert set(groups[fit]).isdisjoint(dev.physical_group)
    assert set(groups[fit]).isdisjoint(groups[cfg["split"]["calibration"]])
    hh = np.load(DATA / "hours.npy")
    assert np.all(np.diff(hh) == 1)
    train = np.load(DATA / "train.npy", mmap_mode="r")[..., 0]
    rows = []
    for s in (17, 42):
        rows += survey(s, train, g, groups, fit, hh)
    logs = pd.DataFrame(rows)
    table(HERE / "sampling_counts.csv", logs)
    d = np.load(DATA / "dev.npy", mmap_mode="r")[..., 0]
    ts = np.asarray(cfg["origins"]) - hh[0]
    assert np.all(ts >= utc("2019-01-01") - hh[0])
    v = np.isfinite(d[ts[:, None] + np.arange(7)])
    entries = []
    for label, ids in cfg["split"]["layouts"].items():
        assert np.isin(ids, fit).all()
        valid = np.isfinite(train[ts][:, ids])
        entries.append(
            dict(
                layout=label,
                slots=len(ids),
                groups=len(set(groups[ids])),
                reports_min=valid.sum(1).min(),
                reports_median=np.median(valid.sum(1)),
                reports_max=valid.sum(1).max(),
                issues=len(ts),
            )
        )
    table(HERE / "development_support.csv", pd.DataFrame(entries))
    dump(
        HERE / "sampling_audit.json",
        dict(
            inputs=files,
            counts=digest(HERE / "sampling_counts.csv"),
            support=digest(HERE / "development_support.csv"),
            sites=v.any(0).sum(1).tolist(),
            cases=v.sum((0, 2)).tolist(),
            fully_observed=report(v.all(1).sum(1)),
            monitor=len(cfg["monitor_indices"]),
            label_period=[int(hh[0]), int(hh[-1])],
            group_overlap=0,
        ),
    )
    print(logs.to_string(index=False), flush=True)
    print(read(HERE / "sampling_audit.json")["sites"])


if __name__ == "__main__":
    run()
