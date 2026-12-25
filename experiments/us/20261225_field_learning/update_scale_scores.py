"""Verification of predictive mean calibration after one more hour arrives."""

import numpy as np
import pandas as pd
from domain import table
from next_hour_scores import six_scores, NAMES
from resampling import DRAWS, Blocks, Macro, stats, time_sum
from update_scale import NEW, TAGS, SEEDS, ANALYTIC, outputs, means, evidence
from thinning import sample

PRIMARY = (
    "ref_spectral-spectral",
    "fit_spectral-ref_spectral",
    "fit_spectral-fresh",
    "combined-fresh",
)
SECONDARY = (
    "combined-fit_fresh",
    "fit_fresh-fresh",
    "combined-fit_spectral",
    "fresh-prior",
    "spectral-prior",
    "spectral-field",
    "field-prior",
    *(f"fit_{k}-{k}" for k in ANALYTIC),
    *(f"ref_{k}-{k}" for k in ANALYTIC if k != "spectral"),
    *(f"fit_{k}-ref_{k}" for k in ANALYTIC if k != "spectral"),
    "fit_spectral-fit_field",
    "fit_field-fit_neural",
)
FAMILY = tuple(f"{ep}:{key}" for key in PRIMARY for ep in ("now", "h5"))


def load(seed):
    raw = means(seed)
    with np.load(outputs(seed)) as pkt:
        raw.update(zip(NEW, pkt["forecast"]))
    assert tuple(raw) == TAGS
    return raw


def pooled(macro, error):
    ok = macro.observed & macro.eligible[None]
    squared = np.where(ok, error**2, 0.0)
    block = macro.blocks
    index = np.eye(block.A.shape[1])[block.s]

    def aggregate(values):
        base = np.einsum("tqh,qr->trh", time_sum(values, block.t), index, optimize=True)
        z = (block.B @ base.reshape(len(base), -1)).reshape(
            len(block.B), -1, values.shape[-1]
        )
        return np.einsum("dr,drh->dh", block.A, z)

    n = aggregate(ok.astype(float))
    assert n.min() > 0
    result = aggregate(squared) / n
    np.testing.assert_allclose(
        result[0], squared.sum((0, 1)) / ok.sum((0, 1)), rtol=1e-11, atol=1e-10
    )
    return np.column_stack([result, result[:, 1:].mean(-1)])


def analyse(raw, truth, ix, loader=load, draws=DRAWS, minimum=30, required=120):
    y = truth[ix, :, :6].astype(float)
    block = Blocks(raw["ts"][ix], raw["q"], draws=draws, anchor=raw["ts"][0])
    macro = Macro(
        block, np.isfinite(y), minimum, np.isfinite(truth[:, :, :6]).sum(0) >= required
    )
    est = {"macro_rmse": {}, "pooled_mse": {}}
    rows = []
    for seed in SEEDS:
        bank = loader(seed)
        for name in TAGS:
            err = bank[name] - y
            for label, x in zip(est, (six_scores(macro, err), pooled(macro, err))):
                scores = est[label]
                scores[name] = scores.get(name, 0.0) + x / len(SEEDS)
                rows.append(
                    dict(seed=seed, metric=label, model=name, **dict(zip(NAMES, x[0])))
                )
        del bank
    parts = []
    for label, bank in est.items():
        for pair in (*PRIMARY, *SECONDARY):
            a, b = pair.split("-")
            bank[pair] = bank[a] - bank[b]
        columns = {
            ep + ":" + key: v[:, i]
            for key, v in bank.items()
            for i, ep in enumerate(NAMES)
        }
        t = stats(columns, FAMILY if label == "macro_rmse" else None)
        t[["lead", "model"]] = t.name.str.split(":", expand=True)
        parts.append(t.drop(columns="name").assign(metric=label))
    return pd.DataFrame(rows), pd.concat(parts, ignore_index=True)


def run(raw, y, folder, manifest, draws=DRAWS):
    assert evidence() == manifest["fixed"]["update_scale"]
    parts = analyse(raw, y, sample(raw)[0], draws=draws)
    prev = pd.read_csv(folder / "next_hour_scores.csv")
    out = parts[1]
    joint = out[out.metric == "macro_rmse"].merge(
        prev, on=["lead", "model"], validate="one_to_one"
    )
    assert set(
        (
            "fresh",
            "prior",
            "neural",
            "field",
            "spectral",
            "fresh-prior",
            "field-prior",
            "spectral-field",
            "spectral-prior",
        )
    ) == set(joint.model)
    assert len(joint) == 9 * len(NAMES)
    for col in ("estimate", "lo", "hi", "se"):
        np.testing.assert_allclose(
            joint[col + "_x"], joint[col + "_y"], rtol=1e-10, atol=2e-10
        )
    table(folder / "update_scale_fits.csv", parts[0])
    table(folder / "update_scale_scores.csv", out)
