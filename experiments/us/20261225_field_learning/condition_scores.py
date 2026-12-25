"""Verify reference assimilations and score matched current-only comparisons."""

import numpy as np
import pandas as pd

import thinning
from conditioning import PLAN, HOME, GROUPS, INDEX, layout, MODES, ANALYTIC, SCALE
from domain import HERE, WORK, STORE, inputs, digest, read, dump, table
from resampling import Blocks, Macro, DRAWS, ENDPOINTS, stats, ratio
from law_intervals import crps

SEEDS = thinning.SEEDS
RULES = thinning.TYPES
Q90 = 1.6448536269514722
FIRST = ("field-prior", "field-neural", "field-broad", "field-current")
LATE = ("spectral-field", "spectral-reverse")
SHOW = (
    *FIRST,
    *LATE,
    "current-prior",
    "neural-prior",
    "broad-prior",
    "spectral-prior",
    "spectral-current",
    "history-current",
    "history-field",
)
METRICS = (
    "mse",
    "bias",
    "nll",
    "crps",
    "cover90",
    "width90",
    "variance",
    "movement",
    "product",
    "variance_drop",
    "gain",
    "rerun_difference2",
)


def path(name, seed):
    return HOME / f"{name}_{seed}.npz"


def inspect(data, name, seed, ix, first, nxt):
    from seal import weight_path

    p = path(name, seed)
    record = read(p.with_suffix(".json"))
    assert record["reference"] == digest(STORE / "references.npz")
    assert record["file"] == digest(p)
    assert record["weights"] == digest(weight_path("continued", seed))
    assert record["core"] == digest(WORK / "core/wet_field.py")
    assert record["seed"] == seed and record["layout"] == name
    assert record["rule"] == digest(PLAN)
    for source, sha in record["sources"].items():
        assert digest(HERE / source) == sha
    info = record["diagnostics"]
    new = data["z"][data["ts"][ix] - data["start"]][:, nxt]
    counts = np.isfinite(new).sum(1)
    assert info["slots"] == len(nxt) and info["maximum"] == counts.max()
    assert info["minimum"] == counts.min() and info["mean_count"] == counts.mean()
    sparse = thinning.HOME / name / "cpu" / f"continued_{seed}.npz"
    assert info["sparse"] == digest(sparse)
    with np.load(p) as v, np.load(sparse) as ref:
        for k, t in (("ix", ix), ("first", first), ("nxt", nxt)):
            np.testing.assert_array_equal(v[k], t)
        raw = v["forecast"]
        assert raw.shape == (len(MODES), 2, len(ix), 150, 7)
        assert np.isfinite(raw).all() and raw[:, 1].min() > 0
        np.testing.assert_array_equal(raw[0, 0], ref["p"])
        np.testing.assert_array_equal(raw[0, 1], ref["s"] * SCALE)
        for tag in ANALYTIC:
            assert (raw[MODES.index(tag), 1] <= raw[0, 1] + 1e-12).all()
        for tag in ("spectral", "reverse"):
            np.testing.assert_allclose(
                raw[MODES.index(tag), ..., 0],
                raw[MODES.index("field"), ..., 0],
                atol=2e-11,
                rtol=0,
            )
    return dict(record, receipt=digest(p.with_suffix(".json")))


def evidence(inventory=False, create=False):
    if inventory and not INDEX.is_file():
        return dict(pending=[INDEX.name], issued=len(list(HOME.glob("*.json"))))
    if create:
        thinning.open_plan()
    data = inputs()
    rows = [
        inspect(data, name, s, ix, first, nxt)
        for name, ix, first, nxt in layout(data)
        for s in SEEDS
    ]
    assert len(rows) == 16
    meta = dict(
        runs=rows,
        models=list(MODES),
        groups=digest(GROUPS),
        rule=digest(PLAN),
        reference=digest(thinning.REG),
        implementation=digest(HERE / "condition_scores.py"),
    )
    if create:
        dump(INDEX, meta)
    assert read(INDEX) == meta
    return dict(verification=digest(INDEX), files=len(rows), issue_count=669)


def moments(obs, mean, sd, base, base_sd, rerun):
    err = obs - mean
    d = mean - base
    return dict(
        mse=err**2,
        bias=-err,
        nll=np.log(sd) + 0.5 * ((err / sd) ** 2 + np.log(2 * np.pi)),
        crps=crps(err, sd),
        cover90=(abs(err) <= Q90 * sd).astype(float),
        width90=2 * Q90 * sd,
        variance=sd**2,
        movement=d**2,
        product=err * d,
        variance_drop=base_sd**2 - sd**2,
        gain=(obs - base) ** 2 - err**2,
        rerun_difference2=(mean - rerun) ** 2,
    )


def pool(values, eligible, block):
    """Aggregate sufficient sums, without repeating the observations for each fit."""
    n = len(block.time)
    m = block.A.shape[1]
    group = block.t[:, None] * m + block.s[None, :]
    group = group[eligible]
    weights = (block.B[:, :, None] * block.A[:, None, :]).reshape(len(block.B), -1)
    count = np.bincount(group, minlength=n * m)
    assert count.sum() == eligible.sum()
    den = weights @ count
    assert den.min() > 0
    out = {}
    for method, v in values.items():
        matrix = np.array(
            [np.bincount(group, v[k][eligible], minlength=n * m) for k in METRICS]
        )
        pred = ratio(weights @ matrix.T, den[:, None])
        np.testing.assert_allclose(
            pred[0],
            [v[k][eligible].mean() for k in METRICS],
            atol=1.0e-10,
            rtol=1.0e-10,
        )
        out[method] = dict(zip(METRICS, pred.T))
        s = out[method]
        np.testing.assert_allclose(
            s["movement"] + 2 * s["product"], s["gain"], atol=1.0e-8, rtol=1.0e-10
        )
    return out


def load(name, seed):
    with np.load(path(name, seed)) as z:
        return z["forecast"]


def analyse(raw, truth, loader=load, draws=DRAWS):
    ix, _, _ = thinning.sample(raw)
    y = truth[ix].astype(float)
    block = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
    macro = Macro(block, np.isfinite(y), 30, np.isfinite(truth).sum(0) >= 120)
    valid = np.isfinite(y) & macro.eligible[None]
    if not valid.any(axis=(0, 1)).all():
        raise ValueError("Empty lead")
    estimates = {}
    by_fit = []
    effect = []
    pooled = []
    measures = (0, 6)
    for policy in RULES:
        sums = {h: {tag: {} for tag in MODES} for h in measures}
        station = {tag: [] for tag in MODES}
        for j in range(thinning.N):
            name = f"{policy}_48_{j}"
            for seed in SEEDS:
                t = loader(name, seed)
                assert t.shape == (len(MODES), 2, *y.shape) and t[:, 1].min() > 0
                assert np.isfinite(t).all()
                for tag, (m, s) in zip(MODES, t):
                    score = macro.evaluate(m - y)[:, 0, 0, :]
                    station[tag].append(score)
                    by_fit.append(
                        dict(
                            layout=name,
                            seed=seed,
                            model=tag,
                            **dict(zip(ENDPOINTS, score[0])),
                        )
                    )
                    for k in measures:
                        v = moments(
                            y[..., k],
                            m[..., k],
                            s[..., k],
                            t[0, 0, ..., k],
                            t[0, 1, ..., k],
                            t[MODES.index("current"), 0, ..., k],
                        )
                        dest = sums[k][tag]
                        for label, record in v.items():
                            if label in dest:
                                dest[label] += record
                            else:
                                dest[label] = record
                del t
        size = thinning.N * len(SEEDS)
        group = {tag: np.mean(values, axis=0) for tag, values in station.items()}
        for tag, a in group.items():
            assert len(station[tag]) == size
            estimates[policy + ":" + tag] = a
        for k in measures:
            for result in sums[k].values():
                for v in result.values():
                    v /= size
            data = pool(sums[k], valid[..., k], block)
            for tag, data0 in data.items():
                pooled.append(
                    stats(data0).assign(
                        policy=policy, method=tag, lead=k, n=int(valid[..., k].sum())
                    )
                )
            for pair in SHOW:
                first, second = pair.split("-")
                changes = {col: data[first][col] - data[second][col] for col in METRICS}
                pooled.append(
                    stats(changes).assign(
                        policy=policy, method=pair, lead=k, n=int(valid[..., k].sum())
                    )
                )
    for h, lead in enumerate(ENDPOINTS):
        table0 = {key: value[:, h] for key, value in estimates.items()}
        family = []
        for policy in RULES:
            for pair in SHOW:
                first, second = pair.split("-")
                key = policy + ":" + pair
                table0[key] = (
                    table0[policy + ":" + first] - table0[policy + ":" + second]
                )
                if (h == 0 and pair in FIRST) or (h == 6 and pair in LATE):
                    family.append(key)
        assert len(family) == (8 if h == 0 else 4 if h == 6 else 0)
        effect.append(stats(table0, family or None).assign(lead=lead))
    return (
        pd.DataFrame(by_fit),
        pd.concat(effect, ignore_index=True),
        pd.concat(pooled, ignore_index=True),
    )


def run(raw, y, folder, manifest, draws=DRAWS):
    assert evidence() == manifest["fixed"]["conditioning"]
    parts = analyse(raw, y, draws=draws)
    base = pd.read_csv(folder / "thinning_scores.csv", dtype={"model": str})
    for policy in RULES:
        a = parts[1].loc[parts[1].name == policy + ":prior"].set_index("lead")
        b = base.loc[
            (base.allocation == policy + "_48") & (base.model == "continued"), ENDPOINTS
        ]
        np.testing.assert_allclose(
            a.loc[ENDPOINTS, "estimate"].to_numpy(),
            b.iloc[0].to_numpy(),
            atol=1e-8,
            rtol=0,
        )
    for name, part in zip(("fits", "scores", "moments"), parts):
        table(folder / f"conditioning_{name}.csv", part)


if __name__ == "__main__":
    print(evidence(create=True))
