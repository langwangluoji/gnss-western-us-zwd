"""Seal snapshot corrections, then score frozen means and update components."""

import numpy as np
import pandas as pd

import condition_scores
import thinning
from conditioning import INDEX as PARENT, MODES, SCALE, layout
from domain import HERE, STORE, WORK, digest, dump, inputs, read, table
from snapshot import (
    HOME,
    INDEX,
    PLAN,
    MEANS,
    PARTS,
    path,
    reports,
    describe_reports,
    assemble,
    design,
    risk,
)
from resampling import Blocks, Macro, DRAWS, ENDPOINTS, ratio, stats

DIAGNOSTICS = HERE / "snapshot_design.csv"
FAMILY = ("centred-current", "odd-current", "odd-centred", "odd-field")
EXTRA = (
    "centred-field",
    "centred-prior",
    "odd-prior",
    "current-prior",
    "current-field",
)


def load(name, seed):
    packet = condition_scores.load(name, seed)
    parent = {tag: packet[MODES.index(tag)] for tag in ("prior", "current", "field")}
    with np.load(path(name, seed)) as z:
        centre, reflected = z["centre"].astype(float), z["reverse"].astype(float)
        sd = {tag: v[1] for tag, v in parent.items()}
        sd.update(centre=z["centre_sd"] * SCALE, reverse=z["reverse_sd"] * SCALE)
    assert all(np.isfinite(a).all() and a.min() > 0 for a in sd.values())
    mu, comp = assemble(
        parent["prior"][0],
        parent["current"][0],
        parent["field"][0],
        centre,
        reflected,
    )
    return mu, comp, sd


def check(parent, raw, name, seed, ix, first, nxt):
    f = path(name, seed)
    receipt = f.with_suffix(".json")
    row = read(receipt)
    r = parent[name, seed]
    assert row["seed"] == seed and row["layout"] == name
    assert row["file"] == digest(f)
    assert row["parent"] == digest(PARENT)
    assert row["reference"] == digest(STORE / "references.npz")
    assert row["weights"] == r["weights"] and row["source_packet"] == r["file"]
    assert row["rule"] == digest(PLAN)
    assert row["core"] == digest(WORK / "core/wet_field.py")
    for source, sha in row["sources"].items():
        assert sha == digest(HERE / source)
    with np.load(f) as x:
        for key, a in (("ix", ix), ("first", first), ("nxt", nxt)):
            np.testing.assert_array_equal(x[key], a)
        z = raw["z"][np.ix_(raw["ts"][ix] - raw["start"], nxt)]
        for key, rep in zip(("centre", "reverse"), reports(z, x["b"])):
            assert describe_reports(rep) == row["diagnostics"][key]
            for label in (key, key + "_sd"):
                assert x[label].shape == (len(ix), 150, 7)
                assert np.isfinite(x[label]).all()
    return dict(row, receipt=digest(receipt))


def evidence(inventory=False, create=False):
    if inventory and not INDEX.is_file():
        return dict(pending=[INDEX.name], issued=len(list(HOME.glob("*.json"))))
    raw = inputs()
    if create:
        thinning.open_plan()
        condition_scores.evidence()
    parent = {(r["layout"], r["seed"]): r for r in read(PARENT)["runs"]}
    records = []
    diagnostics = []
    for name, ix, first, nxt in layout(raw):
        for seed in thinning.SEEDS:
            row = check(parent, raw, name, seed, ix, first, nxt)
            records.append(row)
            if create:
                values = design(*load(name, seed))
                diagnostics.append(
                    pd.DataFrame(values).assign(
                        layout=name,
                        seed=seed,
                        policy=name.split("_48_")[0],
                        requests=len(ix) * 150,
                        lead=np.arange(7),
                    )
                )
    assert len(records) == 16
    if create:
        table(DIAGNOSTICS, pd.concat(diagnostics, ignore_index=True))
    meta = dict(
        runs=records,
        parent=digest(PARENT),
        study=digest(PLAN),
        checks=digest(DIAGNOSTICS),
        implementation=digest(HERE / "snapshot_scores.py"),
    )
    if create:
        dump(INDEX, meta)
    assert meta == read(INDEX)
    return dict(index=digest(INDEX), files=len(records), issue_count=669)


def pool(data, valid, blocks):
    """Equal-size layout/seed averaging is linear here. RMSEs are separate."""
    g = blocks.t[:, None] * len(blocks.space) + blocks.s[None, :]
    idx = g[valid]
    weights = (blocks.B[:, :, None] * blocks.A[:, None, :]).reshape(len(blocks.B), -1)

    def aggregate(a):
        return np.bincount(idx, weights=a, minlength=weights.shape[1])

    count = weights @ aggregate(None)
    if count.min() <= 0:
        raise ValueError("No paired information")
    out = {k: ratio(weights @ aggregate(v[valid]), count) for k, v in data.items()}
    np.testing.assert_allclose(
        [a[0] for a in out.values()],
        [a[valid].mean() for a in data.values()],
        rtol=1e-10,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        out["gain"], sum(out["share_" + p] for p in PARTS), atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        out["prior"] - out["current"], out["gain"], atol=1e-9, rtol=0
    )
    for k in FAMILY + EXTRA:
        a, b = k.split("-")
        out[k] = out[a] - out[b]
    return out


def analyse(raw, truth, loader=load, draws=DRAWS):
    ix = thinning.sample(raw)[0]
    y = truth[ix].astype(float)
    b = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
    macro = Macro(b, np.isfinite(y), 30, np.isfinite(truth).sum(0) >= 120)
    valid = np.isfinite(y) & macro.eligible[None]
    by_fit = []
    rows = []
    pooled = []
    table0 = {}
    family = []
    n = thinning.N * len(thinning.SEEDS)
    for policy in thinning.TYPES:
        eu = {tag: [] for tag in MEANS}
        sums = {k: {} for k in (0, 6)}
        for j in range(thinning.N):
            name = f"{policy}_48_{j}"
            for seed in thinning.SEEDS:
                mu, comp, _ = loader(name, seed)
                for tag, values in mu.items():
                    a = macro.evaluate(values - y)[:, 0, 0, :]
                    eu[tag].append(a)
                    by_fit.append(
                        dict(
                            layout=name,
                            seed=seed,
                            model=tag,
                            **dict(zip(ENDPOINTS, a[0])),
                        )
                    )
                for k, terms in sums.items():
                    result = risk(
                        y[..., k],
                        {r: v[..., k] for r, v in mu.items()},
                        {r: v[..., k] for r, v in comp.items()},
                    )
                    for r, val in result.items():
                        if r not in terms:
                            terms[r] = val / n
                        else:
                            terms[r] += val / n
                del mu, comp, _
        points = {k: np.mean(v, axis=0) for k, v in eu.items()}
        for pair in FAMILY + EXTRA:
            a, c = pair.split("-")
            points[pair] = points[a] - points[c]
        for key, x in points.items():
            table0[policy + ":" + key] = x
        family.extend(policy + ":" + key for key in FAMILY)
        for k, terms in sums.items():
            estimates = pool(terms, valid[..., k], b)
            pooled.append(
                stats(estimates).assign(
                    policy=policy, lead=k, n=int(valid[..., k].sum())
                )
            )
    assert len(family) == 8
    for i, lead in enumerate(ENDPOINTS):
        x = {key: a[:, i] for key, a in table0.items()}
        rows.append(stats(x, family if i == 0 else None).assign(lead=lead))
    return (
        pd.DataFrame(by_fit),
        pd.concat(rows, ignore_index=True),
        pd.concat(pooled, ignore_index=True),
    )


def run(raw, y, folder, manifest, draws=DRAWS):
    assert evidence() == manifest["fixed"]["snapshot"]
    parts = analyse(raw, y, draws=draws)
    old = pd.read_csv(folder / "conditioning_fits.csv")
    keys = ["layout", "seed", "model"]
    left = (
        parts[0].loc[parts[0].model.isin(("prior", "current", "field"))].set_index(keys)
    )
    right = old.set_index(keys).loc[left.index]
    assert len(left) == 48 and right.index.is_unique
    np.testing.assert_allclose(left[ENDPOINTS], right[ENDPOINTS], atol=1e-8, rtol=0)
    for name, frame in zip(("fits", "scores", "moments"), parts):
        table(folder / f"snapshot_{name}.csv", frame)


if __name__ == "__main__":
    print(evidence(create=True))
