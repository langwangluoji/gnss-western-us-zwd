"""Paired station estimates for the network thinning protocol."""

import numpy as np
import pandas as pd

import thinning as plan
from domain import HERE, STORE, WORK, read, table, digest, inputs
from resampling import Blocks, Macro, DRAWS, stats, ENDPOINTS, endpoints, ratio
from catalog import PRED, SEEDS

BASIC = ("kriging", "idw")
METHODS = (*plan.FITS, *BASIC)
COMPARATORS = ("kriging", "101", "attention", "idw")
ENTRY = HERE / "thinning_issued.csv"
SCALE = HERE / "dependence_fit.json"
INTERVAL = 1.6448536269514722


def evidence(inventory=False):
    if inventory and not ENTRY.is_file():
        return {"pending": ENTRY.name}
    from seal import weight_path

    src = plan.check()
    raw = inputs()
    ix, sets, fail = plan.sample(raw)
    rows = pd.read_csv(ENTRY, dtype={"model": str})
    index = rows.set_index(["layout", "model", "seed"], verify_integrity=True)
    assert len(index) == 136
    assert rows.backend.eq("cpu").all() and rows.batch.eq(4).all()
    repeat = {}
    assert len(ix) == src["common"]
    assert set(src["files"]) == {"full", *sets}
    for name, h in src["files"].items():
        base = plan.HOME / name
        with np.load(base / "geometry.npz") as packet:
            assert digest(base / "geometry.npz") == h
            np.testing.assert_array_equal(packet["ix"], ix)
            for tag in BASIC:
                assert (
                    packet[tag].shape == (len(ix), 150)
                    and np.isfinite(packet[tag]).all()
                )
            keep = sets.get(name, np.ones(len(raw["g"]), bool))
            np.testing.assert_array_equal(packet["kept"], keep)
            np.testing.assert_array_equal(
                packet["count"],
                np.isfinite(raw["z"][raw["ts"][ix] - raw["start"]][:, keep]).sum(-1),
            )
            assert packet["count"].min() >= 24
        for tag in plan.FITS:
            for s in SEEDS:
                rec = index.loc[(name, tag, s)]
                path = base / "cpu" / f"{tag}_{s}.npz"
                d = read(path.with_suffix(".json"))
                assert rec["values"] == digest(path) == d["values"]
                assert rec["weights"] == digest(weight_path(tag, s)) == d["weights"]
                assert rec["code"] == digest(HERE / "thin_issue.py") == d["code"]
                assert d["registration"] == digest(plan.REG) and d["predict"] == digest(
                    HERE / "predict.py"
                )
                assert d["core"] == digest(WORK / "core/wet_field.py")
                assert (
                    d["seed"] == s
                    and d["model"] == tag
                    and d["layout"] == name
                    and d["issues"] == len(ix)
                )
                assert d["inactive_check"] <= 1e-5
                with np.load(path) as pkt:
                    assert set(pkt.files) == (
                        {"p", "s"} if tag == "continued" else {"p"}
                    )
                    for k in pkt.files:
                        value = pkt[k]
                        assert np.isfinite(value).all() and value.shape == (
                            len(ix),
                            150,
                            7,
                        )
                        if k == "s":
                            assert value.min() > 0
                        if name == "full":
                            original = PRED / path.name
                            assert (
                                digest(original)
                                == read(original.with_suffix(".json"))["data"]
                            )
                            with np.load(original) as prev:
                                delta = np.abs(value.astype(float) - prev[k][ix])
                            repeat[f"{tag}_{s}_{k}"] = dict(
                                mean=float(delta.mean()), maximum=float(delta.max())
                            )
                            if delta.mean() > 0.02:
                                raise ValueError("Large CPU / GPU disagreement")
    return dict(
        reference=digest(plan.REG),
        issued=digest(ENTRY),
        networks=len(sets),
        issues=len(ix),
        packets=len(index),
        full_replay=repeat,
        scale=digest(SCALE),
        inputs=digest(STORE / "references.npz"),
    )


def packets(name, ix):
    folder = plan.HOME / name
    with np.load(folder / "geometry.npz") as g:
        np.testing.assert_array_equal(g["ix"], ix)
        for k in BASIC:
            p = g[k].astype(float)
            yield k, 0, np.broadcast_to(p[..., None], (*p.shape, 7)), None
    cal = np.asarray(read(SCALE)["scale"])
    for tag in plan.FITS:
        for s in SEEDS:
            f = f"{tag}_{s}.npz"
            path = folder / "cpu" / f
            idx = slice(None)
            with np.load(path) as g:
                p = g["p"][idx].astype(float)
                sd = g["s"][idx].astype(float) * cal if tag == "continued" else None
            yield tag, s, p, sd


def station_check(err, mask):
    n = mask.sum(0)
    u = np.sqrt(ratio(np.where(mask, err**2, 0).sum(0), n))
    return endpoints(np.nanmean(u, 0))


def collect(name, ix, y, macro, stream=None):
    if stream is None:
        stream = packets(name, ix)
    bank = {k: [] for k in METHODS}
    summary = []
    interval = []
    valid = np.isfinite(y) & macro.eligible[None]
    for model, s, p, sd in stream:
        assert p.shape == y.shape and np.isfinite(p).all()
        err = p - y
        risk = macro.evaluate(err)[:, 0, 0, :]
        np.testing.assert_allclose(
            risk[0], station_check(err, valid), rtol=0, atol=1e-8
        )
        bank[model].append(risk)
        summary.append(
            dict(layout=name, model=model, seed=s, **dict(zip(ENDPOINTS, risk[0])))
        )
        if sd is not None:
            assert model == "continued" and sd.min() > 0
            for k in range(7):
                mask = valid[..., k]
                u = sd[..., k][mask]
                e = err[..., k][mask]
                interval.append(
                    dict(
                        layout=name,
                        seed=s,
                        lead=k,
                        pairs=len(e),
                        coverage=np.mean(np.abs(e) <= INTERVAL * u),
                        width=2 * INTERVAL * np.mean(u),
                        rmse=np.sqrt(np.mean(e**2)),
                        rms_sd=np.sqrt(np.mean(u**2)),
                        standardized=np.sqrt(np.mean((e / u) ** 2)),
                    )
                )
    assert all(len(v) == (1 if k in BASIC else 2) for k, v in bank.items())
    return {k: np.mean(v, axis=0) for k, v in bank.items()}, summary, interval


def comparisons(scores):
    full = scores["full"]
    values = {}
    family = []
    for policy in plan.TYPES:
        for n in plan.SIZES:
            name = f"{policy}_{n}"
            current = scores[name]
            for k in METHODS:
                values[f"{name}:loss:{k}"] = current[k] - full[k]
            for base in COMPARATORS:
                effect = current["111"] - current[base]
                values[f"{name}:111-{base}"] = effect
                key = f"{name}:change:111-{base}"
                values[key] = effect - (full["111"] - full[base])
                if n == 48 and base in ("kriging", "101"):
                    family.append(key)
    for n in plan.SIZES:
        for k in METHODS:
            values[f"spread-random_{n}:{k}"] = (
                scores[f"spread_{n}"][k] - scores[f"random_{n}"][k]
            )
    assert len(family) == 4 and len(set(family)) == 4
    return values, family


def run(data, y, folder, manifest, draws=DRAWS):
    if manifest is not None:
        assert evidence() == manifest["fixed"]["thinning"]
    ix, layouts, _ = plan.sample(data)
    block = Blocks(data["ts"][ix], data["q"], draws=draws, anchor=data["ts"][0])
    ys = y[ix].astype(float)
    rows = []
    diagnostics = []
    estimates = {}
    macro = Macro(block, np.isfinite(ys), 30, np.isfinite(y).sum(0) >= 120)
    for name in ("full", *layouts):
        a, b, c = collect(name, ix, ys, macro)
        estimates[name] = a
        rows.extend(b)
        diagnostics.extend(c)
    grouped = {"full": estimates["full"]}
    for rule in plan.TYPES:
        for n in plan.SIZES:
            key = f"{rule}_{n}"
            layouts1 = [estimates[f"{key}_{i}"] for i in range(plan.N)]
            grouped[key] = {
                k: np.mean([r[k] for r in layouts1], axis=0) for k in METHODS
            }
    totals = [
        dict(allocation=k, model=m, **dict(zip(ENDPOINTS, d[m][0])))
        for k, d in grouped.items()
        for m in METHODS
    ]
    diffs, family = comparisons(grouped)
    effects = pd.concat(
        [
            stats(
                {k: v[:, i] for k, v in diffs.items()}, family if i == 0 else None
            ).assign(lead=ep)
            for i, ep in enumerate(ENDPOINTS)
        ],
        ignore_index=True,
    )
    cnt = macro.eligible
    counts = pd.DataFrame(
        dict(
            lead=np.arange(7),
            stations=cnt.sum(0),
            issues=len(ix),
            pairs=(np.isfinite(ys) & cnt[None]).sum((0, 1)),
        )
    )
    table(folder / "thinning_counts.csv", counts)
    table(folder / "thinning_scores.csv", pd.DataFrame(totals))
    table(folder / "thinning_effects.csv", effects)
    table(folder / "thinning_layouts.csv", pd.DataFrame(rows))
    table(folder / "thinning_intervals.csv", pd.DataFrame(diagnostics))
