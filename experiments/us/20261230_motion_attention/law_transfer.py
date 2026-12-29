"""Decompose the signed-minus-unsigned contrast using the existing four train/test cells.

This is a post hoc diagnostic of matched_design.json. No fitting or model selection.
Public runs use the template contrasts. --private verifies against all 32 saved
terminal predictions and regenerates the two exact posterior means on the CPU.
"""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from verify_public import ROOT, bands, csv, verify_files

INDEX = ["backbone", "fit", "test", "seed", "template"]
BACKBONES = ("attention", "111")
LAWS = ("M", "G")
SEEDS = (17, 42)
UNITS = ROOT / "law_transfer_units.csv"
SUMMARY = ROOT / "law_transfer.csv"


def contrasts(mm, mg, gm, gg):
    """First letter = training law. Each argument is a signed minus unsigned MSE."""
    eval_m, eval_g = mm - mg, gm - gg
    fit_m, fit_g = mm - gm, mg - gg
    return dict(
        MM=mm,
        MG=mg,
        GM=gm,
        GG=gg,
        evaluation_given_fit_M=eval_m,
        evaluation_given_fit_G=eval_g,
        training_given_test_M=fit_m,
        training_given_test_G=fit_g,
        evaluation_average=(eval_m + eval_g) / 2,
        training_average=(fit_m + fit_g) / 2,
        interaction=eval_m - eval_g,
    )


def private_units(manifest):
    from matched_field import BASE, matched_cases
    from world import sha

    # Regenerate the two targets on the registered templates in the stored order.
    rows, posterior = [], {law: [] for law in LAWS}
    for tag, _, cases in matched_cases():
        rows.append(tag)
        for law, (_, post, _) in zip(LAWS, cases, strict=True):
            posterior[law].append(post[..., 0])
    assert len(rows) == len(set(rows)) == 192
    truth = {k: np.stack(v) for k, v in posterior.items()}
    scores = pd.read_csv(BASE / "per_layout.csv")
    scores = scores.query("h==0 and output=='point'").set_index(
        ["backbone", "fit", "test", "seed", "arm", "template", "layout", "mask"]
    )
    tags = pd.MultiIndex.from_tuples(rows, names=["template", "layout", "mask"])
    out = []
    largest = 0
    for b, fit, test, seed in product(BACKBONES, LAWS, LAWS, SEEDS):
        pred = {}
        for arm in ("signed", "unsigned"):
            key = f"{fit}_{test}_{b}_{arm}_{seed}"
            path = BASE / (key + ".npz")
            assert sha(path) == manifest["files"][key]
            with np.load(path, allow_pickle=False) as z:
                pred[arm] = z["pred"][..., 0].astype(float)
            assert pred[arm].shape == truth[test].shape == (192, 128, 8)
        s, u = pred["signed"], pred["unsigned"]
        gap = ((s - u) * (s + u - 2 * truth[test])).mean(axis=(1, 2))
        ref = scores.xs((b, fit, test, seed), level=INDEX[:-1]).excess
        saved = (ref.loc["signed"] - ref.loc["unsigned"]).reindex(tags)
        np.testing.assert_allclose(gap, saved, rtol=0, atol=2e-11)
        largest = max(largest, abs(gap - saved.values).max())
        for t, x in pd.Series(gap, index=tags).groupby(level="template").mean().items():
            out.append((b, fit, test, seed, t, x))
    print("Checked 32 predictions and 3072 paired cells. Max discrepancy", largest)
    return pd.DataFrame(out, columns=[*INDEX, "difference"]).sort_values(
        INDEX, ignore_index=True
    )


def summary(frame):
    idx = pd.MultiIndex.from_product(
        [BACKBONES, LAWS, LAWS, SEEDS, range(500, 524)], names=INDEX
    )
    data = frame.set_index(INDEX)["difference"].sort_index()
    assert data.index.is_unique and not len(idx.symmetric_difference(data.index))
    assert np.isfinite(data).all()
    means = csv("matched/means.csv").query("output=='point' and h==0")
    z = means.pivot(index=INDEX[:-1], columns="arm", values="excess")
    np.testing.assert_allclose(
        data.groupby(level=INDEX[:-1]).mean().reindex(z.index),
        z.signed - z.unsigned,
        rtol=0,
        atol=2e-9,
    )
    unit = csv("matched/units.csv").pivot(
        index=["backbone", "fit", "seed", "template"], columns="arm", values="excess"
    )
    diag = frame[frame.fit == frame.test].set_index(unit.index.names)["difference"]
    np.testing.assert_allclose(
        diag.reindex(unit.index), unit.signed - unit.unsigned, rtol=0, atol=2e-11
    )
    primary = csv("matched/primary.csv").set_index(["backbone", "law"])
    names, samples = [], []
    for b in BACKBONES:
        c = contrasts(
            *(
                data.loc[(b, x, y)].unstack("seed").sort_index().to_numpy()
                for x, y in product(LAWS, LAWS)
            )
        )
        total = c["evaluation_average"] + c["training_average"]
        np.testing.assert_allclose(total, c["MM"] - c["GG"], atol=1e-13)
        np.testing.assert_allclose(
            total.mean(), primary.loc[(b, "M-G"), "effect"], rtol=0, atol=1e-10
        )
        for key, vals in c.items():
            names.append((b, key))
            samples.append(vals)
    cube = np.stack(samples, axis=-1)
    assert cube.shape == (24, 2, 22)
    result = pd.DataFrame(names, columns=["backbone", "term"])
    result[["seed17", "seed42"]] = cube.mean(0).T
    result[["estimate", "sim_lo", "sim_hi"]] = bands(cube.mean(1), 931722)
    assert np.isfinite(result.select_dtypes("number")).all().all()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest = verify_files("matched")
    if args.write and not args.private:
        parser.error("Writing requires verification against the saved predictions.")
    if args.private:
        frame = private_units(manifest)
        if args.write:
            frame.to_csv(UNITS, index=False, float_format="%.17g")
        pd.testing.assert_frame_equal(frame, csv(UNITS.name), rtol=0, atol=2e-11)
    table = summary(csv(UNITS.name))
    if args.write:
        table.to_csv(SUMMARY, index=False, float_format="%.15g")
    pd.testing.assert_frame_equal(table, csv(SUMMARY.name), rtol=0, atol=1e-11)
    print(table.round(5).to_string(index=False))
