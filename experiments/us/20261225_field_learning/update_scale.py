"""Calibrate reference standard deviations or project an update onto masked errors."""

import argparse
import numpy as np
import pandas as pd

from domain import HERE, digest, dump, read, table
import next_hour_scores as hour
import thinning
from update_scale_oof import BANK, PLAN, MODES, SEEDS, training, metadata

FIT = HERE / "update_scale_fit.json"
INDEX = HERE / "update_scale_issued.json"
DEV = HERE / "update_scale_development.csv"
OUT = BANK / "issued"
ANALYTIC = ("neural", "field", "spectral")
PROJECTION = (*ANALYTIC, "fresh")
TAGS = (
    *MODES,
    *("ref_" + k for k in ANALYTIC),
    *("fit_" + k for k in PROJECTION),
    "combined",
)
NEW = TAGS[len(MODES) :]


def moments(y, baseline, shift):
    a, b = np.asarray(baseline, float), np.asarray(shift, float)
    good = np.broadcast_to(np.isfinite(y), a.shape)
    assert np.isfinite(a[good]).all() and np.isfinite(b[good]).all()
    err = np.where(good, y - a, 0)
    x = np.where(good, b, 0)
    axes = tuple(range(a.ndim - 1))
    num = (err * x).sum(axes)
    den = (x * x).sum(axes)
    return num, den, (err**2).sum(axes), good.sum(axes)


def project(y, baseline, alternative, bound):
    """A separate scalar slope for each lead, without an intercept."""
    shift = alternative - baseline
    num, den, base, count = moments(y, baseline, shift)
    if (count == 0).any() or (den <= 0).any():
        raise ValueError("Degenerate update")
    alpha = np.clip(num / den, 0, bound)
    residual = (den * alpha - num) / count
    gap = np.maximum(residual * alpha, residual * (alpha - bound))
    assert float(gap.max()) < 1e-9
    x = baseline + shift * alpha
    _, _, loss, _ = moments(y, x, shift)
    np.testing.assert_allclose(
        loss / count,
        (base + alpha**2 * den - 2 * alpha * num) / count,
        atol=1e-10,
        rtol=1e-11,
    )
    assert np.all(loss <= base + 1e-7)
    return alpha


def adjust(bank, model):
    result = {k: bank[k] for k in MODES}
    prior = result["prior"]
    for k in PROJECTION:
        step = result[k] - prior
        if k in ANALYTIC:
            result["ref_" + k] = prior + step / model["gamma"]
        result["fit_" + k] = prior + step * np.array(model["alpha"][k])
    result["combined"] = result["fresh"] + np.array(model["weight"]) * (
        result["fit_spectral"] - result["fresh"]
    )
    return {k: result[k] for k in TAGS}


def fit(y, values, u):
    m = {tag: values[:, i] for i, tag in enumerate(MODES)}
    gamma = float(np.sqrt(np.mean(u**2)))
    assert gamma > 0 and np.isfinite(gamma)
    alpha = {k: project(y, m["prior"], m[k], 2).tolist() for k in PROJECTION}
    scaled = m["prior"] + (m["spectral"] - m["prior"]) * np.array(alpha["spectral"])
    weight = project(y, m["fresh"], scaled, 1)
    model = dict(alpha=alpha, weight=weight.tolist(), gamma=gamma, uses=len(u))
    scores = adjust(m, model)
    table0 = []
    for key, x in scores.items():
        num, den, sse, n = moments(y, m["prior"], x - m["prior"])
        _, _, risk, _ = moments(y, x, x - m["prior"])
        np.testing.assert_allclose(
            risk / n, (sse + den - 2 * num) / n, atol=1e-10, rtol=1e-11
        )
        for i in range(len(n)):
            table0.append(
                dict(
                    model=key,
                    lead=i,
                    records=int(n[i] // len(SEEDS)),
                    pooled_rmse=np.sqrt(risk[i] / n[i]),
                    movement=den[i] / n[i],
                    post_product=(num[i] - den[i]) / n[i],
                    gain=(sse[i] - risk[i]) / n[i],
                )
            )
    assert len(table0) == len(TAGS) * 6
    return model, pd.DataFrame(table0)


def train():
    thinning.open_plan()
    y, bank, z, receipts = training()
    model, records = fit(y, bank, z)
    table(DEV, records)
    record = dict(
        model=model,
        sources=metadata(),
        predictions=receipts,
        development=digest(DEV),
        code=digest(HERE / "update_scale.py"),
        plan=digest(PLAN),
    )
    dump(FIT, record)
    print(model, flush=True)


def means(seed):
    a = hour.load(seed)
    return {tag: a[hour.MODES.index(tag), 0] for tag in MODES}


def check():
    meta = read(FIT)
    assert meta["sources"] == metadata() and meta["development"] == digest(DEV)
    assert meta["code"] == digest(HERE / "update_scale.py") and meta["plan"] == digest(
        PLAN
    )
    y, bank, z, receipts = training()
    model, data = fit(y, bank, z)
    assert receipts == meta["predictions"] and model == meta["model"]
    pd.testing.assert_frame_equal(data, pd.read_csv(DEV), atol=1e-10, rtol=1e-9)
    return model


def outputs(seed):
    return OUT / f"updates_{seed}.npz"


def evidence(inventory=False, create=False):
    if inventory and not INDEX.exists():
        return dict(
            pending=[INDEX.name],
            folds=len(list((BANK / "pseudo_query").glob("*.json"))),
        )
    if create:
        thinning.open_plan()
    parent = hour.evidence()
    model = check()
    files = []
    for seed in SEEDS:
        original = means(seed)
        desired = adjust(original, model)
        with np.load(hour.path(seed)) as v:
            ts, names = v["ts"], v["names"]
        data = np.stack([desired[k] for k in NEW])
        p = outputs(seed)
        if create:
            thinning.arrays(p, ts=ts, names=names, forecast=data)
        with np.load(p) as f:
            np.testing.assert_array_equal(f["ts"], ts)
            np.testing.assert_array_equal(f["names"], names)
            assert data.shape == (len(NEW), 669, 150, 6) and np.isfinite(data).all()
            np.testing.assert_allclose(f["forecast"], data, rtol=0, atol=1e-11)
        files.append(dict(seed=seed, source=digest(hour.path(seed)), sha=digest(p)))
    meta = dict(
        training=digest(FIT),
        origin=parent,
        issued=files,
        plan=digest(PLAN),
        methods=list(NEW),
        code=digest(HERE / "update_scale.py"),
    )
    if create:
        dump(INDEX, meta)
    assert read(INDEX) == meta
    return dict(issued=digest(INDEX), members=len(files), updates=len(NEW))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "issue", "check"])
    stage = parser.parse_args().stage
    if stage == "fit":
        train()
    else:
        print(evidence(create=stage == "issue"))
