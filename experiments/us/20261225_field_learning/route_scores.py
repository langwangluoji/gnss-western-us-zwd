"""Crossed key and query effects, grouped at the site before aggregation."""

import numpy as np
import pandas as pd
from domain import HERE, ROOT, WORK, STORE, read, digest, table
from catalog import SEEDS, means
from resampling import Blocks, Macro, ENDPOINTS, stats, DRAWS

ROUTES = ("route_edge", "route_node", "route_shared_edge", "route_shared")
KEYS = ("101", "111", *ROUTES)
FAMILY = ("edge", "node", "interaction")
FITS = WORK / "route"
FROZEN = STORE / "route"
INDEX = HERE / "route_issued.csv"


def inspect_training():
    lock = FITS / "lock.json"
    meta = read(lock)
    assert (
        tuple(meta["tags"]) == ROUTES
        and tuple(meta["seeds"]) == SEEDS
        and meta["steps"] == 26000
    )
    for name, sha in meta["inputs"].items():
        file = WORK / "core/wet_field.py" if name == "export_sha256" else ROOT / name
        assert digest(file) == sha
    for tag in ROUTES:
        for seed in SEEDS:
            src = FITS / f"{tag}_{seed}"
            rec = read(src / "receipt.json")
            assert rec["steps"] == 26000 and rec["arm"] == tag and rec["seed"] == seed
            assert rec["lock"] == digest(lock)
            for k, f in [
                ("dev", "errors.npz"),
                ("curve", "log.jsonl"),
                ("weights", "final.pt"),
            ]:
                assert digest(src / f) == rec[k]
    return digest(lock)


def evidence(inventory=False):
    if inventory and not INDEX.is_file():
        return dict(pending=[INDEX.name])
    lock = inspect_training()
    idx = pd.read_csv(INDEX)
    assert len(idx) == 8 and not idx.duplicated(["model", "seed"]).any()
    assert set(idx.model) == set(ROUTES) and set(idx.seed) == set(SEEDS)
    for x in idx.itertuples():
        name = f"{x.model}_{x.seed}"
        receipt = FITS / name / "receipt.json"
        path = FROZEN / f"{name}.npz"
        assert (
            x.lock == lock
            and x.training == digest(receipt)
            and read(receipt)["weights"] == x.weights
        )
        assert x.issue == digest(HERE / "route_issue.py") and x.inference == digest(
            HERE / "predict.py"
        )
        assert x.references == digest(
            STORE / "references.npz"
        ) and x.estimates == digest(path)
        with np.load(path) as f:
            assert f["p"].shape == (2676, 150, 7) and np.isfinite(f["p"]).all()
    return dict(
        lock=lock,
        index=digest(INDEX),
        development=digest(HERE / "route_development.csv"),
        changes=digest(HERE / "route_development_ci.csv"),
    )


def contrasts(panel):
    a, b, c, d, e, f = (panel[k] for k in KEYS)
    assert np.isfinite(a).all()
    # a=neither, b=both, c=edge, d=node, e=shared edge, f=shared both.
    out = {
        "edge": ((c - a) + (b - d)) / 2,
        "node": ((d - a) + (b - c)) / 2,
        "interaction": (b - d) - (c - a),
        "edge_without_node": c - a,
        "node_without_edge": d - a,
        "edge_with_node": b - d,
        "node_with_edge": b - c,
        "joint": b - a,
        "shared_edge_minus_neither": e - a,
        "shared_both_minus_neither": f - a,
        "node_shared": f - e,
        "query_with_edge": c - e,
        "query_with_both": b - f,
        "query_by_node": (b - c) - (f - e),
    }
    np.testing.assert_allclose(out["joint"], out["edge"] + out["node"], atol=1e-12)
    np.testing.assert_allclose(
        out["query_by_node"],
        out["query_with_both"] - out["query_with_edge"],
        atol=1e-12,
    )
    return out


def evaluate(ts, q, y, stream, minimum, draws=DRAWS):
    block = Blocks(ts, q, draws=draws)
    metric = Macro(block, np.isfinite(y), minimum)
    rows = []
    scores = {k: [] for k in KEYS}
    single = {}
    for tag, seed, layout, error in stream:
        m = metric.evaluate(error)[:, :, 0]
        assert (tag, seed, layout) not in single
        single[tag, seed, layout] = m[0, 0]
        rows.append(
            dict(model=tag, seed=seed, layout=layout, **dict(zip(ENDPOINTS, m[0, 0])))
        )
        scores[tag].append(m)
    counts = {len(x) for x in scores.values()}
    assert len(counts) == 1 and next(iter(counts)) in (2, 6)
    panel = {k: np.mean(x, axis=0) for k, x in scores.items()}
    for seed, layout in sorted({(s, l) for k, s, l in single}):
        delta = contrasts({k: single[k, seed, layout] for k in KEYS})
        rows.extend(
            dict(model=tag, seed=seed, layout=layout, **dict(zip(ENDPOINTS, v)))
            for tag, v in delta.items()
        )
    all_scores = {**panel, **contrasts(panel)}
    values = []
    for i, mode in enumerate(("two_way", "time")):
        for j, h in enumerate(ENDPOINTS):
            ci = stats(
                {k: v[:, i, j] for k, v in all_scores.items()},
                simultaneous=FAMILY if mode == "two_way" and h == "now" else None,
            )
            values.append(
                ci.assign(
                    endpoint=h,
                    sampling=mode,
                    min_sites=int(metric.eligible[:, 1:].sum(0).min())
                    if j == 7
                    else int(metric.eligible[:, j].sum()),
                )
            )
    return pd.DataFrame(rows), pd.concat(values, ignore_index=True)


def development():
    from dev_statistics import dev_data, get

    inspect_training()
    ts, q, y, labels = dev_data()

    def stream(density):
        for name in KEYS:
            for seed in SEEDS:
                if name in ROUTES:
                    with np.load(FITS / f"{name}_{seed}" / "errors.npz") as f:
                        np.testing.assert_array_equal(f["origins"], ts)
                        np.testing.assert_array_equal(f["layouts"], labels)
                        errors = f["errors"]
                else:
                    errors = get(name, seed, ts, labels)[0]
                for k, lbl in enumerate(labels):
                    if round(100 * float(lbl.split("_")[-1])) == density:
                        yield name, seed, lbl, errors[k]

    raw, summary = [], []
    for density in (10, 20, 40):
        per_seed, ci = evaluate(ts, q, y, stream(density), 1)
        print(
            density,
            ci.loc[
                (ci.sampling == "two_way") & (ci.endpoint == "now"),
                ["name", "estimate", "lo", "hi"],
            ]
            .round(4)
            .to_string(index=False),
            flush=True,
        )
        raw.append(per_seed.assign(density=density))
        summary.append(ci.assign(density=density))
    table(HERE / "route_development.csv", pd.concat(raw, ignore_index=True))
    table(HERE / "route_development_ci.csv", pd.concat(summary, ignore_index=True))


def western(sample, y, folder, manifest):
    assert manifest["fixed"]["routing"] == evidence()

    def stream():
        for name in KEYS[:2]:
            for seed, p in means(name, None):
                yield name, seed, "west", p.astype(float) - y
        for name in ROUTES:
            for seed in SEEDS:
                with np.load(FROZEN / f"{name}_{seed}.npz") as packet:
                    for item in ("ts", "names"):
                        np.testing.assert_array_equal(packet[item], sample[item])
                    yield name, seed, "west", packet["p"].astype(float) - y

    per_seed, ci = evaluate(sample["ts"], sample["q"], y, stream(), 120)
    baseline = pd.read_csv(folder / "means.csv", dtype={"model": str})
    for tag in KEYS[:2]:
        expected = baseline[(baseline.model == tag) & (baseline.region == "all")][
            ENDPOINTS
        ].to_numpy()[0]
        for mode in ("two_way", "time"):
            checked = (
                ci[(ci.sampling == mode) & (ci.name == tag)]
                .set_index("endpoint")
                .loc[ENDPOINTS, "estimate"]
            )
            np.testing.assert_allclose(checked, expected, atol=1e-7, rtol=0)
    table(folder / "route_seed.csv", per_seed)
    table(folder / "route_ci.csv", ci)
    print("Routing components checked", flush=True)


if __name__ == "__main__":
    development()
