"""Reconstruct paired synthetic estimates from lightweight, public tables only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_bytes())


def csv(path):
    return pd.read_csv(ROOT / path, float_precision="round_trip")


def check(path, expected):
    p = (ROOT / path).resolve()
    if (
        not p.is_relative_to(ROOT.parent)
        or hashlib.sha256(p.read_bytes()).hexdigest() != expected
    ):
        raise ValueError(f"Changed file {path}")


def verify_files(directory):
    manifest = read(directory + "/manifest.json")
    for p, h in manifest.get("sources", manifest.get("source", {})).items():
        check(p, h)
    for p, h in manifest.get("tables", manifest.get("published", {})).items():
        check(directory + "/" + p + ("" if p.endswith(".csv") else ".csv"), h)
    if "runs" in manifest:
        check(directory + "/runs.json", manifest["runs"])
    return manifest


def bands(samples, seed):
    # Reconstruct using resampling frequencies instead of slicing trajectories.
    n = len(samples)
    draws = np.random.default_rng(seed).integers(n, size=(4096, n))
    counts = np.array([np.bincount(row, minlength=n) for row in draws])
    delta = counts @ samples / n
    estimate = samples.mean(0)
    se = delta.std(0, ddof=1)
    multiplier = np.quantile(np.max(abs(delta - estimate) / se, axis=1), 0.95)
    return np.stack(
        (estimate, estimate - multiplier * se, estimate + multiplier * se), axis=1
    )


def verify_runs(directory):
    initial, seen, training = {}, {}, {}
    records = read(directory + "/runs.json")
    for r in records:
        key = (r.get("law", "M"), r["seed"])
        assert r["steps"] == r["updates"] == 8000 and r["batch"] == 4
        assert r["train"] == training.setdefault(key, r["train"])
        b = r["backbone"]
        start = (b, r["seed"])
        assert initial.setdefault(start, r["initial_native"]) == r["initial_native"]
        if r["arm"] != "native":
            assert seen.setdefault(start, r["initial"]) == r["initial"]
        assert r["parameters"] == {"attention": 472317, "111": 471883}[b] + (
            17 if r["arm"] != "native" else 0
        )
        for p, h in r["source"].items():
            if p == "base":
                check("../20261229_attention_field/real_models.py", h)
            elif p != "export":
                check(p, h)
    assert (
        len(records)
        == {"synthetic": 12, "matched": 24, "pair_read_results": 16}[directory]
    )


def verify_synthetic():
    verify_files("synthetic")
    verify_runs("synthetic")
    table = csv("synthetic/primary.csv")
    df = csv("synthetic/units.csv")
    assert len(df) == 24 * 12 and len(table) == 8
    arrays = []
    for row in table.itertuples():
        x = df[df.backbone == row.backbone].pivot(
            index=["template", "seed"], columns="arm", values=row.output
        )
        d = (x.signed - x[row.control]).unstack("seed")
        assert d.shape == (24, 2)
        arrays.append(d.mean(axis=1).to_numpy())
        np.testing.assert_allclose([row.delta17, row.delta42], d.mean(0), atol=1e-10)
        np.testing.assert_allclose(
            [row.control_mse, row.signed_mse], [x[row.control].mean(), x.signed.mean()]
        )
        assert row.passes == bool(
            (d.mean(0) < 0).all() and row.hi < 0 and row.percent >= 1
        )
    recovered = bands(np.stack(arrays, 1), 317991)
    np.testing.assert_allclose(recovered, table[["effect", "lo", "hi"]], atol=1e-10)
    w = csv("synthetic/width_overrides.csv")
    assert (w.query("width==0 and change=='zero'").response2 == 0).all()
    f = csv("synthetic/main_overrides.csv")
    for key in ("h", "seed", "mask", "layout", "backbone"):
        assert key in f
    x = f.pivot(
        index=["h", "seed", "mask", "layout", "backbone"],
        columns="change",
        values="response2",
    )
    np.testing.assert_allclose(x.reverse, 4 * x.zero, atol=1e-8)
    return int(table.passes.sum())


def verify_matched():
    verify_files("matched")
    verify_runs("matched")
    table = csv("matched/primary.csv")
    units = csv("matched/units.csv")
    x = csv("matched/means.csv")
    np.testing.assert_allclose(
        x.excess, x.departure - x.twice_alignment + x.available, atol=1.0e-8
    )
    assert (x.query("test=='G'").available == 0).all()
    arrays = []
    for entry in table.itertuples():
        a = units[units.backbone == entry.backbone].pivot(
            index=["template", "seed"], columns=["fit", "arm"], values="excess"
        )
        d = {k: a[k].signed - a[k].unsigned for k in ("M", "G")}
        d["M-G"] = d["M"] - d["G"]
        delta = d[entry.law].unstack("seed")
        np.testing.assert_allclose(delta.mean(0), [entry.delta17, entry.delta42])
        arrays.append(delta.mean(1).to_numpy())
    np.testing.assert_allclose(
        bands(np.stack(arrays, 1), 931722), table[["effect", "lo", "hi"]], atol=1e-9
    )


def verify_analytic():
    m = verify_files("mechanism")
    check("mechanism/gate.json", m["gate"])
    s = csv("mechanism/templates.csv")
    main = s.query("h==0 and output=='point'")
    for seed in (17, 42):
        ratio = 1 - main[f"gate{seed}_excess"].sum() / main.equal_excess.sum()
        np.testing.assert_allclose(ratio, m["gate_recovery"][str(seed)], atol=1e-10)
    r = csv("mechanism/restricted.csv")
    assert (
        (r.kkt < 2.0e-7).all()
        and (r.unrestricted <= r.nonnegative).all()
        and (r.nonnegative <= r.simplex).all()
    )
    for name in ("ambiguity", "uncertainty", "reference", "persistence"):
        verify_files(name)
    cu = csv("ambiguity/cue.csv")
    for row in cu.itertuples():
        np.testing.assert_allclose(
            row.map, 4 * row.equal * (1 - row.accuracy), atol=1.0e-8
        )
    info = read("persistence/centering.json")
    for path, h in info["sources"].items():
        check(path, h)
    check("persistence/centering.csv", info["table"])
    u = csv("uncertainty/units.csv")
    c = csv("uncertainty/intervals.csv")
    assert list(c.world) == ["G", "M"]
    np.testing.assert_allclose(
        bands(u[["G", "M"]].to_numpy(), 113081), c[["effect", "lo", "hi"]], atol=1e-11
    )
    s = csv("uncertainty/scores.csv").query(
        "quartile==0 and output in ['on','pair_on']"
    )
    assert s.groupby(["world", "h", "output"]).log.std().max() < 1e-10


def verify_capacity():
    verify_files("capacity")
    verify_files("orientation")
    x = csv("capacity/risks.csv")
    assert len(x) == 56
    assert x.query("axis=='across'").gain_mm2.abs().max() < 1e-9
    m = x.query("axis=='along'").pivot(index="read", columns="mask", values="gain_mm2")
    np.testing.assert_allclose(m.complete, 2 * m.coincident, atol=1e-10)
    np.testing.assert_allclose(m.complete, 4 * m.independent, atol=1e-10)
    np.testing.assert_allclose(m.alternating, 0, atol=1e-10)
    np.testing.assert_allclose(m.loc["two_channel"], m.loc["posterior"], atol=1e-10)
    np.testing.assert_allclose(
        2 * m.loc["scalar_ratio_monotone_bound"],
        m.loc["magnitude"] + m.loc["posterior"],
        atol=1e-10,
    )
    q = csv("orientation/units.csv")
    assert (
        len(q) == 192 and q.groupby(["backbone", "seed", "output"]).size().eq(24).all()
    )
    np.testing.assert_allclose(q.label_average, 0.5 * (q.unsigned + q.U_swapped))
    np.testing.assert_allclose(q.label_average, q.U0 + q.U_term)
    np.testing.assert_allclose(q.adjusted, q.signed - q.U0)
    summary = csv("orientation/summary.csv")
    keys = ["backbone", "seed", "output"]
    original = q.groupby(keys).mean(numeric_only=True)
    expected = summary.set_index(keys).sort_index()
    np.testing.assert_allclose(original[expected.columns], expected)


def verify_sampling():
    verify_files("sampling")
    support = csv("sampling/support.csv")
    assert len(support) == 192
    assert (support.total == 132).all() and (support.across == 7484).all()
    assert (support.groupby(["template", "layout"])["mask"].nunique() == 2).all()
    data = csv("sampling/units.csv")
    out = csv("sampling/risk.csv").query("h==0 and output=='point'")
    keys = ["backbone", "arm", "contrast"]
    assert len(data) == 288
    for x in (data, csv("sampling/means.csv")):
        np.testing.assert_allclose(x.posterior, x.known + x.ambiguity, atol=1e-10)
        np.testing.assert_allclose(x.risk, x.excess + x.posterior, atol=1e-10)
    metrics = ["known", "ambiguity", "posterior", "excess", "risk", "realized"]
    idx = np.random.default_rng(831094).integers(24, size=(4096, 24))
    for key, x in data.groupby(keys):
        w = x.set_index("template").sort_index()
        assert list(w.index) == list(range(200, 224))
        samples = w[metrics].to_numpy()
        sim = samples[idx].mean(1)
        expected = np.vstack(
            [samples.mean(0), np.quantile(sim, [0.025, 0.975], axis=0)]
        )
        obs = out.set_index(keys).sort_index().loc[key].set_index("metric")
        np.testing.assert_allclose(
            expected.T, obs.loc[metrics, ["effect", "lo", "hi"]], atol=1e-10
        )


def verify_innovation():
    verify_files("innovation")
    data = csv("innovation/units.csv")
    keys = ["backbone", "arm", "output", "h"]
    result = (
        csv("innovation/summary.csv").set_index(keys + ["mask", "metric"]).sort_index()
    )
    assert len(data) == 2304 and len(result) == 648
    for a, b in (
        (data.useful, 2 * data.alignment - data.response),
        (data.information - data.useful, data.missed),
        (data.common + data.missed, data.excess),
    ):
        np.testing.assert_allclose(a, b, atol=1e-10)
    assert (data.alignment**2 <= data.response * data.information + 1e-10).all()
    assert (
        data.groupby(["template", "mask", "output", "h"]).information.std().max()
        < 1e-10
    )
    cols = [
        "information",
        "response",
        "alignment",
        "missed",
        "common",
        "useful",
        "excess",
        "one_draw",
    ]
    idx = np.random.default_rng(811091).integers(24, size=(4096, 24))
    weights = np.array([np.bincount(x, minlength=24) for x in idx]) / 24
    for key, group in data.groupby(keys):
        values = {}
        for mask, rows in group.groupby("mask"):
            assert (
                len(rows) == 48 and (rows.groupby("template").seed.nunique() == 2).all()
            )
            array = rows.groupby("template")[cols].mean().to_numpy()
            t = np.vstack([array.mean(0), weights @ array])
            values[mask] = np.column_stack([t, t[:, 5] / t[:, 0]])
            assert (values[mask][:, -1] <= 1 + 1e-10).all()
        values["block_minus_spread"] = values["block"] - values["spread"]
        for mask, y in values.items():
            expected = np.vstack([y[0], np.quantile(y[1:], [0.025, 0.975], axis=0)])
            rows = result.loc[(*key, mask)].loc[
                cols + ["fraction"], ["estimate", "lo", "hi"]
            ]
            np.testing.assert_allclose(expected.T, rows, atol=1e-10)
    audit = csv("innovation/identity.csv").set_index(keys)
    np.testing.assert_allclose(
        audit.residual, audit.estimate + audit.effect, atol=1e-10
    )
    measured = result.xs(
        ("block_minus_spread", "information"), level=["mask", "metric"]
    )
    np.testing.assert_allclose(audit.estimate, measured.loc[audit.index, "estimate"])
    ref = (
        csv("sampling/risk.csv")
        .query("contrast=='mask' and metric=='posterior'")
        .set_index(keys)
    )
    np.testing.assert_allclose(audit.effect, ref.loc[audit.index, "effect"])


def verify_asynchronous():
    verify_files("asynchronous")
    units = csv("asynchronous/units.csv")
    ranks = csv("asynchronous/ranks.csv")
    assert len(units) == 288 and len(ranks) == 12
    supported = ranks.query("layout!='line'")
    for k in ("cross_8_full", "cross_12_full", "joint_8_full", "joint_12_full"):
        assert (supported[k] == 384).all()
    assert (
        supported.remaining_curvature_min.min() > 0
        and supported.remaining_prediction_min.min() > 0
    )
    assert (ranks.query("layout=='line'").cross_12_full == 0).all()
    assert (units.query("pattern=='staggered'").all_rectangles == 0).all()
    assert units.query("pattern=='staggered' or reports==2").evidence_rms.max() < 1e-11
    assert np.allclose(units.query("layout=='line'").raw_accuracy, 0.5)
    assert np.allclose(units.query("layout=='line'").raw_gain, 0)
    draws = np.random.default_rng(773691).integers(24, size=(4096, 24))
    table = csv("asynchronous/summary.csv").set_index(
        ["layout", "reports", "pattern", "metric"]
    )
    assert len(table) == 144
    for (geo, n), frame in units.groupby(["layout", "reports"]):
        for col in table.index.unique("metric"):
            x = frame.pivot(index="template", columns="pattern", values=col)
            w = x.assign(staggered_minus_grouped=x.staggered - x.grouped)
            assert list(w.index) == list(range(700, 724))
            for pattern, values in w.items():
                arr = values.to_numpy()
                lo, hi = np.quantile(arr[draws].mean(1), [0.025, 0.975])
                np.testing.assert_allclose(
                    table.loc[(geo, n, pattern, col)], [arr.mean(), lo, hi], atol=1e-10
                )
    receipt = verify_files("pair_read_results/gate")
    g = csv("pair_read_results/gate/units.csv")
    keys = ["read", "mask", "seed"]
    assert len(g) == 1152 and (g.groupby(keys).size() == 48).all()
    u = g.groupby(keys).mean(numeric_only=True).drop(columns="template")
    u["recovery"] = 1 - u.regret / u.equal
    reported = csv("pair_read_results/gate/summary.csv").set_index(keys).sort_index()
    np.testing.assert_allclose(u[reported.columns], reported, atol=1e-10)
    np.testing.assert_allclose(
        u.loc[("rectangle", "staggered3"), "recovery"], 0, atol=1e-10
    )
    assert receipt["trigger"] == bool(
        (u.loc[("pair", "staggered3"), "recovery"] >= 0.1).all()
    )


def verify_pairs():
    name = "pair_read_results"
    info = verify_files(name)
    verify_runs(name)
    df = csv(name + "/units.csv")
    table = csv(name + "/primary.csv")
    assert len(table) == 6 and len(df) == 384 and len(info["predict_hashes"]) == 16
    np.testing.assert_allclose(
        df.gate_reverse, 2 * (df.gate_zero + df.energy), atol=1e-9
    )
    assert df.query("arm=='rectangle'").energy.max() < 1e-10
    means = csv(name + "/means.csv").query(
        "mask=='staggered3' and law=='M' and output=='point' and h==0"
    )
    keys = ["arm", "backbone", "seed"]
    check = means.set_index(keys).sort_index()
    raw = df.groupby(keys).mean(numeric_only=True).drop(columns="template")
    np.testing.assert_allclose(check[raw.columns], raw, atol=1e-10, equal_nan=True)
    arrays = []
    for row in table.itertuples():
        block = df[df.backbone == row.backbone].pivot(
            index=["template", "seed"], columns="arm", values="excess"
        )
        d = (block.pair_S - block[row.control]).unstack("seed")
        assert list(d.index) == list(range(900, 924))
        np.testing.assert_allclose([row.delta17, row.delta42], d.mean(0), atol=1.0e-10)
        arrays.append(d.mean(1).to_numpy())
        rel = -100 * d.mean().mean() / block[row.control].mean()
        np.testing.assert_allclose(row.percent, rel, atol=1.0e-10)
        assert row.passes == bool(
            row.hi < 0 and d.mean().max() < 0 and (row.control == "native" or rel >= 1)
        )
    np.testing.assert_allclose(
        bands(np.stack(arrays, 1), 117314), table[["effect", "lo", "hi"]], atol=1.0e-10
    )
    assert info["mechanism"] == bool(table[table.control != "native"].passes.all())
    assert info["native"] == bool(table[table.control == "native"].passes.all())
    assert info["overall"] == bool(table.passes.all())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    verify_analytic()
    verify_capacity()
    verify_sampling()
    verify_asynchronous()
    print("Matched masks, asynchronous schedules and fixed-expert gate verified")
    print("Analytic, ambiguity, probability and reference checks passed")
    print("Synthetic contrasts passing:", verify_synthetic(), "of 8")
    if (ROOT / "matched/manifest.json").exists():
        verify_matched()
        print("Matched-law estimates and six intervals verified")
    if (ROOT / "innovation/manifest.json").exists():
        verify_innovation()
        print("Conditional replay identities and 648 paired intervals verified")
    if (ROOT / "pair_read_results/manifest.json").exists():
        verify_pairs()
        print("Two-endpoint network test and simultaneous contrasts verified")
