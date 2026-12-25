"""Matched verification across the previous and current issue times."""

import numpy as np
import pandas as pd

from domain import HERE, STORE, WORK, inputs, digest, read, dump, table
from next_hour import HOME, PLAN, INDEX, SOURCES, SCALE, MODES, NAMES, TARGET
from conditioning import ANALYTIC
from condition_scores import moments, pool, METRICS, Q90
from resampling import Blocks, Macro, DRAWS, stats, time_sum, ratio
import thinning

SEEDS = thinning.SEEDS
PRIMARY = (
    "fresh-prior",
    "fresh-clock",
    "field-prior",
    "field-fresh",
    "spectral-field",
    "spectral-reverse",
)
EXTRAS = (
    "clock-prior",
    "field-neural",
    "field-broad",
    "broad-prior",
    "neural-prior",
    "spectral-prior",
    "neural-fresh",
    "spectral-fresh",
)
FAMILY = [f"{NAMES[k]}:{label}" for k in TARGET for label in PRIMARY]
REFERENCE = HERE / "next_hour_references.csv"


def path(seed):
    return HOME / f"continued_{seed}.npz"


def inspect(data, ix, seed):
    from seal import weight_path

    dst = path(seed)
    rec = read(dst.with_suffix(".json"))
    assert rec["seed"] == seed and rec["rule"] == digest(PLAN)
    assert rec["weights"] == digest(weight_path("continued", seed))
    assert rec["core"] == digest(WORK / "core/wet_field.py")
    assert rec["file"] == digest(dst) and rec["backend"] == "cpu"
    assert rec["reference"] == digest(STORE / "references.npz")
    assert rec["sources"] == {name: digest(HERE / name) for name in SOURCES}
    base = thinning.HOME / "full" / "cpu" / dst.name
    assert rec["network"] == digest(base)
    with np.load(dst) as pkt, np.load(base) as old:
        for k, expected in (
            ("ix", ix),
            ("ts", data["ts"][ix]),
            ("names", data["names"]),
            ("refs", data["refs"]),
        ):
            np.testing.assert_array_equal(pkt[k], expected)
        f = pkt["forecast"]
        assert f.shape == (len(MODES), 2, 669, 150, 6) and np.isfinite(f).all()
        assert rec["diagnostics"]["min_sd"] == f[:, 1].min() > 0
        assert (
            max(
                rec["diagnostics"]["replay_max_mean"],
                rec["diagnostics"]["replay_max_sd"],
            )
            < 0.001
        )
        for tag in ANALYTIC:
            assert (f[MODES.index(tag), 1] <= f[0, 1] + 1e-11).all()
        np.testing.assert_array_equal(f[-1, 0], old["p"][:, :, :6])
        np.testing.assert_array_equal(f[-1, 1], old["s"][:, :, :6] * SCALE[:6])
        ref = references(data, ix, seed, pkt)
    return dict(rec, receipt=digest(dst.with_suffix(".json"))), ref


def references(data, ix, seed, pkt):
    use = data["ts"][ix] - data["start"]
    past = np.isfinite(data["z"][use - 1])
    obs = data["z"][use].astype(float)
    mean = pkt["reference_mean"]
    sd = pkt["reference_sd"]
    assert mean.shape == sd.shape == obs.shape == (669, 182)
    assert np.isfinite(mean).all() and np.isfinite(sd).all() and sd.min() > 0
    rows = []
    for tag, mask in (
        ("all", np.ones_like(past)),
        ("previous", past),
        ("resumed", ~past),
    ):
        ok = np.isfinite(obs) & mask
        if not ok.any():
            continue
        error = mean[ok] - obs[ok]
        sigma = sd[ok]
        rows.append(
            dict(
                seed=seed,
                group=tag,
                n=int(ok.sum()),
                codes=int(ok.any(0).sum()),
                bias=error.mean(),
                rmse=np.sqrt((error**2).mean()),
                rms_sd=np.sqrt((sigma**2).mean()),
                z_mean=(error / sigma).mean(),
                z_rms=np.sqrt(((error / sigma) ** 2).mean()),
                cover90=(abs(error) <= Q90 * sigma).mean(),
                width90=2 * Q90 * sigma.mean(),
            )
        )
    return rows


def evidence(inventory=False, create=False):
    if inventory and not INDEX.exists():
        return dict(pending=[INDEX.name], issued=len(list(HOME.glob("*.json"))))
    if create:
        thinning.open_plan()
    data = inputs()
    ix = thinning.sample(data)[0]
    details, records = zip(*(inspect(data, ix, seed) for seed in SEEDS))
    frame = pd.DataFrame([v for d in records for v in d])
    if create:
        table(REFERENCE, frame)
    pd.testing.assert_frame_equal(pd.read_csv(REFERENCE), frame, rtol=1e-9, atol=1e-10)
    meta = dict(
        models=list(MODES),
        times=list(NAMES),
        files=list(details),
        comparisons=FAMILY,
        reference=digest(REFERENCE),
        rule=digest(PLAN),
        evaluation=digest(HERE / "next_hour_scores.py"),
    )
    if create:
        dump(INDEX, meta)
    assert read(INDEX) == meta
    return dict(
        issued=digest(INDEX),
        count=len(details),
        issues=len(ix),
        reports=int(frame.iloc[0].n),
    )


def six_scores(macro, errors):
    if not np.array_equal(np.isfinite(errors), macro.observed):
        raise ValueError("Different verification data")
    total = time_sum(np.where(macro.observed, errors, 0.0) ** 2, macro.blocks.t)
    station = np.sqrt(ratio(macro.expand(total), macro.count))
    a = macro.reduce(np.where(macro.keep, station, 0.0), None)[:, 0, 0, :]
    assert a.shape[-1] == 6
    return np.column_stack([a, a[:, 1:].mean(-1)])


def load(seed):
    with np.load(path(seed)) as p:
        return p["forecast"]


def analyse(raw, truth, ix, loader=load, draws=DRAWS, minimum=30, required=120):
    y = truth[ix, :, :6].astype(float)
    block = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
    macro = Macro(
        block, np.isfinite(y), minimum, np.isfinite(truth[:, :, :6]).sum(0) >= required
    )
    valid = np.isfinite(y) & macro.eligible[None]
    estimates = {tag: [] for tag in MODES}
    pooled = {k: {tag: {} for tag in MODES} for k in TARGET}
    by_fit = []
    for seed in SEEDS:
        f = loader(seed)
        assert f.shape == (len(MODES), 2, *y.shape) and f[:, 1].min() > 0
        assert np.isfinite(f).all()
        for tag, (m, s) in zip(MODES, f):
            values = six_scores(macro, m - y)
            estimates[tag].append(values)
            by_fit.append(dict(seed=seed, model=tag, **dict(zip(NAMES, values[0]))))
            for k in TARGET:
                records = moments(
                    y[..., k],
                    m[..., k],
                    s[..., k],
                    f[0, 0, ..., k],
                    f[0, 1, ..., k],
                    f[-1, 0, ..., k],
                )
                for key, x in records.items():
                    dest = pooled[k][tag]
                    dest[key] = dest.get(key, 0.0) + x / len(SEEDS)
        del f
    mean = {tag: np.mean(scores, axis=0) for tag, scores in estimates.items()}
    for pair in (*PRIMARY, *EXTRAS):
        a, b = pair.split("-")
        mean[pair] = mean[a] - mean[b]
    out = stats(
        {
            ep + ":" + key: v[:, i]
            for key, v in mean.items()
            for i, ep in enumerate(NAMES)
        },
        FAMILY,
    )
    out[["lead", "model"]] = out.name.str.split(":", expand=True)
    diagnostics = []
    for k in TARGET:
        results = pool(pooled[k], valid[..., k], block)
        for pair in (*PRIMARY, *EXTRAS):
            a, b = pair.split("-")
            results[pair] = {c: results[a][c] - results[b][c] for c in METRICS}
        for key, record in results.items():
            diagnostics.append(
                stats(record).assign(
                    model=key,
                    lead=NAMES[k],
                    n=int(valid[..., k].sum()),
                    sites=int(macro.eligible[:, k].sum()),
                )
            )
    return (
        pd.DataFrame(by_fit),
        out.drop(columns="name"),
        pd.concat(diagnostics, ignore_index=True),
    )


def run(raw, y, folder, manifest, draws=DRAWS):
    assert manifest["fixed"]["next_hour"] == evidence()
    ix = thinning.sample(raw)[0]
    parts = analyse(raw, y, ix, draws=draws)
    base = pd.read_csv(folder / "thinning_scores.csv", dtype={"model": str})
    a = base[(base.allocation == "full") & (base.model == "continued")][list(NAMES[:6])]
    b = (
        parts[1]
        .query('model=="fresh"')
        .set_index("lead")
        .loc[list(NAMES[:6]), "estimate"]
    )
    assert len(a) == 1
    np.testing.assert_allclose(a.iloc[0], b, atol=1e-8, rtol=0)
    for key, part in zip(("fits", "scores", "moments"), parts):
        table(folder / f"next_hour_{key}.csv", part)


if __name__ == "__main__":
    print(evidence(create=True))
