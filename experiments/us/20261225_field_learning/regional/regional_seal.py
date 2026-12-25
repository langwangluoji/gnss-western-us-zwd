"""Verify the eight-region prediction manifest before re-reading released targets.

This secondary analysis concerns networks previously assessed at daily resolution.
Use a distinct gate for their hourly scores. No references to western outcome files.
"""

import argparse

import numpy as np
import pandas as pd

from frames import (
    BASE,
    HERE,
    LOCAL,
    MEMBERS,
    REGIONS,
    SOUTH,
    context,
    config,
    positions,
    verify,
    digest,
    read,
    dump,
    timeline,
)
from domain import ROOT, WORK, H
from seal import git, remote, utc_now, weight_path
from adjust_fields import OUTPUT
from reliability import EXPERTS

RECORD = BASE / "forecast_record.json"
SCOPE = BASE.relative_to(ROOT).as_posix()
EXTENDED = (
    "kernel_plan.json",
    "adaptation_plan.json",
    "wide_screen.csv",
    "wide_index.csv",
    "western_reference_folds.csv",
)
NEURAL = (
    "111",
    "011",
    "101",
    "110",
    "full_raw",
    "full_relative",
    "attention",
    "wave",
    "continued",
)
ALIGNED = ("graph", "relative", "attention")


def source_list(west=False):
    sub = [p for p in BASE.glob("*.py")]
    names = list(EXTENDED) + ["protocol.json", "reference_folds.csv", "regions.csv"]
    if west:
        names += ["native_index.csv", "forecast_record.json"]
        group = "western"
    else:
        names += [
            "reference_index.csv",
            "reference_qc.csv",
            "field_index.csv",
            "kriging_index.csv",
            "kriging_screen.csv",
        ]
        group = "external"
    names += [f"layers_{key}_{group}.csv" for key in ("fit", "coefficients", "index")]
    sub.extend(BASE / k for k in names)
    sub.extend(
        HERE / k
        for k in (
            "predict.py",
            "portable.py",
            "domain.py",
            "resampling.py",
            "geostatistics.py",
            "inductive.py",
            "attention_model.py",
            "experiment.py",
        )
    )
    sub.extend(H / k for k in ("products.py", "daily.py", "layouts.json", "acquire.py"))
    if not west:
        for reg in REGIONS:
            exp, _, static, meta, a, b, _, _ = config(reg)
            sub.extend(
                exp / k
                for k in (
                    static + ".csv",
                    meta + ".json",
                    a + "_sources.csv",
                    b + "_sources.csv",
                    a + "_inputs.json",
                    b + "_inputs.json",
                    "release_receipt.json",
                )
            )
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(sub))}


def extra(region, seeds, ts, n):
    west = region == "west"
    suffix = "western" if west else "external"
    idx = pd.read_csv(BASE / "wide_index.csv").set_index("region")
    meta = idx.loc[region]
    p = LOCAL / "wide" / f"{region}.npz"
    assert meta.program == digest(BASE / "wide.py") and meta.forecasts == digest(p)
    size = (len(ts), n)
    with np.load(p) as pk:
        np.testing.assert_array_equal(pk["ts"], ts)
        for k in ("wide", "local"):
            assert pk[k].shape == size and np.isfinite(pk[k]).all()
    rows = pd.read_csv(BASE / f"layers_index_{suffix}.csv").set_index(
        ["region", "seed"]
    )
    stats = pd.read_csv(BASE / f"layers_fit_{suffix}.csv")
    assert stats.gap_mm.max() < 1.0e-5 and stats.gradient.max() < 1.0e-5
    keys = ("half", "blend", *EXPERTS)
    for m in seeds:
        receipt = rows.loc[(region, m)]
        path = OUTPUT / region / f"{m}.npz"
        assert receipt.gate == digest(BASE / "reliability.py")
        assert receipt.issue == digest(
            BASE / "adjust_fields.py"
        ) and receipt.data == digest(path)
        with np.load(path) as data:
            np.testing.assert_array_equal(data["ts"], ts)
            assert set(data.files) == set(keys + ("ts",))
            for k in keys:
                assert data[k].shape == (*size, 7) and np.isfinite(data[k]).all()
            if west:
                source = LOCAL.parent / "predicted" / f"full_relative_{m}.npz"
            else:
                source = LOCAL / "issued" / region / f"relative_aligned_{m}.npz"
            with np.load(source) as inp, np.load(p) as fixed:
                neural = inp["p"].astype(float)
                for name, method in (("wide", "half_wide"), ("local", "half")):
                    check = 0.5 * (fixed[name][..., None] + neural)
                    np.testing.assert_allclose(
                        data[method], check, atol=1.0e-8, rtol=1.0e-11
                    )
                    ratio = (
                        stats[
                            (stats.region == region)
                            & (stats.seed == m)
                            & (stats.layer == ("scalar" if name == "wide" else "blend"))
                        ]
                        .sort_values("lead")
                        .neural_mean.to_numpy(float)
                    )
                    assert len(ratio) == 7 and ratio.min() >= 0 and ratio.max() <= 1
                    avg = ratio * neural + (1.0 - ratio) * fixed[name][..., None]
                    np.testing.assert_allclose(
                        data["scalar" if name == "wide" else "blend"],
                        avg,
                        atol=1.0e-7,
                        rtol=1.0e-9,
                    )
                a = np.minimum(fixed["wide"][..., None], neural)
                b = np.maximum(fixed["wide"][..., None], neural)
                for key in ("geometry", "context"):
                    assert np.all((data[key] >= a - 1.0e-8) & (data[key] <= b + 1.0e-8))


def audit(west=False):
    programs = source_list(west)
    core = digest(WORK / "core/wet_field.py")
    if west:
        from domain import inputs

        sample = inputs()
        rows = pd.read_csv(BASE / "native_index.csv").set_index("seed")
        assert set(rows.index) == set(MEMBERS)
        for m, row in rows.iterrows():
            assert row.weights == digest(weight_path("full_relative", m))
            assert row.program == digest(BASE / "western_inputs.py")
            assert row.cv == digest(LOCAL / "west" / f"native_{m}.npz")
            assert row.test == digest(
                LOCAL.parent / "predicted" / f"full_relative_{m}.npz"
            )
        extra("west", MEMBERS, sample["ts"], len(sample["q"]))
        return dict(
            scope="additional estimates only",
            extra_sites=0,
            programs=programs,
            methods=["local", "wide", "half", "blend", *EXPERTS],
            core=core,
        )
    fields = pd.read_csv(BASE / "field_index.csv", dtype={"name": str, "tag": str})
    krig = pd.read_csv(BASE / "kriging_index.csv").set_index("region")
    assert (
        len(fields) == 208 and not fields.duplicated(["name", "seed", "region"]).any()
    )
    log = []
    cache = {}
    for reg in REGIONS:
        data, _, ids = context(reg)
        ts = data["ts"]
        proof = verify(reg, "reference")
        assert proof["series"] == krig.loc[reg, "ref"]
        kfile = LOCAL / "kriging" / f"{reg}.npz"
        assert digest(kfile) == krig.loc[reg, "data"]
        with np.load(kfile) as g:
            np.testing.assert_array_equal(g["ts"], ts)
            for key in ("idw", "idw_raw", "kriging", "kriging_raw", "local"):
                assert g[key].shape == (len(ts), len(ids)) and np.isfinite(g[key]).all()
        names = set(NEURAL) | {k + "_aligned" for k in ALIGNED}
        if reg in SOUTH:
            names |= {k + "_" + v for k in ALIGNED[:2] for v in ("diurnal", "season")}
        src, dst = positions(reg)
        panel = fields[fields.region == reg]
        assert set(panel.name) == names and len(panel) == len(names) * 2
        for row in panel.itertuples():
            m = int(row.seed)
            assert row.tag in NEURAL and m in MEMBERS
            pair = row.tag, m
            if pair not in cache:
                cache[pair] = digest(weight_path(*pair))
            assert row.weights == cache[pair] and row.source == digest(
                BASE / "apply_fields.py"
            )
            path = LOCAL / "issued" / reg / f"{row.name}_{m}.npz"
            assert row.data == digest(path)
            with np.load(path) as pk:
                np.testing.assert_array_equal(pk["ts"], ts)
                assert (
                    pk["p"].shape == (len(ts), len(ids), 7)
                    and np.isfinite(pk["p"]).all()
                )
                if row.name == "relative_aligned":
                    assert pk["cv"].shape == (len(timeline("2021")), len(src), 7)
        extra(reg, MEMBERS, ts, len(ids))
        log.append(
            dict(
                region=reg,
                models=len(names),
                fits=len(panel),
                sites=len(dst),
                references=len(src),
                issues=len(ts),
            )
        )
    return dict(
        scope="external hourly retrospective", core=core, regions=log, programs=programs
    )


def issue():
    if not __debug__ or (LOCAL / "target").exists() or RECORD.exists():
        raise ValueError("Cannot release")
    content = audit()
    if git("status", "--porcelain", "--", SCOPE):
        raise ValueError("Commit the regional implementation first")
    head = remote()
    dump(RECORD, dict(checked=utc_now(), source=head, content=content))
    print(digest(RECORD), flush=True)


def require_record():
    assert __debug__
    mark = read(RECORD)
    assert mark["content"] == audit()
    name = RECORD.relative_to(ROOT).as_posix()
    change = git("log", "-1", "--format=%H", "--", name)
    assert change and git("rev-parse", f"{change}^") == mark["source"]
    assert RECORD.read_text(encoding="utf8").strip() == git("show", f"{change}:{name}")
    return dict(record=digest(RECORD), published=change, checked_head=remote())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "issue", "verify", "west"])
    action = p.parse_args().action
    if action == "issue":
        issue()
    elif action == "verify":
        print(require_record())
    else:
        rec = audit(action == "west")
        print(
            "verified", len(rec["programs"]), "source digests", rec.get("regions", [])
        )
