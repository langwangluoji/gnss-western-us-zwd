"""Explanatory analysis after all the linked forecast evaluations were observed."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from orthogonal import residuals, covariance_components

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "20261225_stable_cycle"))
from stable_design import F, H, W, Y, BASE, REGIONS, read, write, table, load, digest
from verify_stable import load_panel
from spatial_release import released
from networks import paths, COHORTS, YEARS, checksum, locked, integrity
from synthesis import build
from verification import Panel, ENDPOINTS
from spec import Case


def evaluate(region, group, year, model, base, paths, obs, masks):
    months = pd.date_range(f"{year}-01-01", periods=len(obs)).month.to_numpy()
    rows = []
    for n in (30, 90):
        e = f"D1-{n}"
        col = ENDPOINTS.index(e)
        v = residuals(obs, base, paths, n)
        for support, x in masks.items():
            if x[..., col].any():
                stats = covariance_components(v, x[..., col], months)
            else:
                assert support == "complete"
                stats = dict(sites=0, records=0, positive=0)
                print("Unavailable", group, region, year, e, support, flush=True)
            rows.append(
                dict(
                    region=region,
                    study=group,
                    year=year,
                    model=model,
                    support=support,
                    endpoint=e,
                    **stats,
                )
            )
    return rows


def original():
    old = read(W / "western/years.csv")
    use = old[
        (old.panel == "original")
        & (old.model == "split")
        & (old.baseline == "season")
        & (old.cutoff == 7)
    ]
    cmp = use.set_index(["year", "support", "length"])
    rows = []
    for y in range(2022, 2026):
        p = Panel(Case("original", y))
        sel = {k: p.keep(mode=k) for k in ("standard", "complete")}
        g = evaluate(
            "west",
            "primary",
            y,
            "split",
            p.pred("season"),
            p.pred("split"),
            p.yday,
            sel,
        )
        for r in g:
            h = cmp.loc[(y, r["support"], int(r["endpoint"][3:]))]
            np.testing.assert_allclose(
                [r["gain"], r["early_self"], r["early_cross"]],
                [h.total, h.early_self, h.early_cross],
                rtol=0,
                atol=1e-8,
            )
            assert r["sites"] == h.sites and r["records"] == h.starts
        rows.extend(g)
    return rows


def matched():
    assert load(Y / "evidence/receipt.json")["binding"] == locked()
    cmp = read(Y / "evidence/decomposition.csv")
    key = ["study", "region", "year", "model", "endpoint"]
    prior = cmp.set_index(key)
    archives = integrity().set_index(key[:3])
    rows = []
    for g, reg in COHORTS:
        for year in YEARS:
            p = build(g, reg, year)
            d = paths(p.case, g)
            origin = archives.loc[(g, reg, year)]
            assert origin.season == checksum(d["season"]) and origin.short == checksum(
                d["short"]
            )
            sel = {k: p.keep(mode=k) for k in ("standard", "complete")}
            result = evaluate(
                reg, g, year, "short", d["season"], d["short"], p.yday, sel
            )
            for r in result:
                if r["support"] != "standard":
                    continue
                h = prior.loc[tuple(r[k] for k in key)]
                assert r["sites"] == h.sites and r["records"] == h.starts
                np.testing.assert_allclose(
                    [r["gain"], r["early_self"], r["early_cross"]],
                    [h.total, h.early_self, h.early_cross],
                    rtol=0,
                    atol=1e-8,
                )
            rows.extend(result)
        print(g, reg, len(rows), flush=True)
    return rows


def partial():
    released()
    old = read(F / "evidence/bands.csv").set_index(
        ["region", "support", "model", "endpoint"]
    )
    rows = []
    for reg in REGIONS:
        p = load_panel(reg)
        sel = {k: p.mask(support=k) for k in ("standard", "complete")}
        for label in ("S", "B"):
            name = "short_" + label
            result = evaluate(
                reg, "partial", 2026, name, p.issued[label], p.issued[name], p.obs, sel
            )
            for r in result:
                h = old.loc[(reg, r["support"], name, r["endpoint"])]
                assert r["sites"] == h.sites and r["records"] == h.records
                assert abs(r["full"] - h.rmse) < 1e-9
                assert r["late_add"] == 0.0
            rows.extend(result)
    return rows


def run():
    t = pd.DataFrame(original() + matched() + partial())
    keys = ["study", "region", "year", "model", "support", "endpoint"]
    assert len(t) == (4 + 99 + 6) * 4 and not t.duplicated(keys).any()
    scale = [q for q in t if q not in [*keys, "sites", "records", "positive"]]

    def avg(s, group):
        # For a joint sensitivity use only years with every target list represented.
        valid = (
            s.groupby(["year", "model", "support", "endpoint"])["sites"].transform(
                "min"
            )
            > 0
        )
        s = s[valid].copy()
        u = (
            s.groupby(["support", "model", "endpoint", "year", "region"])[scale]
            .mean()
            .reset_index()
        )
        gg = u.groupby(["support", "model", "endpoint"])
        v = gg[scale].mean().join(gg.year.nunique().rename("years")).reset_index()
        return v.assign(panel=group)

    new = t[~t.study.isin(["primary", "partial"])]
    result = pd.concat(
        [
            avg(t[t.study == "primary"], "primary"),
            avg(new, "nine_regions"),
            avg(new[new.study == "pacific"], "pacific"),
            avg(t[t.study == "partial"], "partial"),
        ],
        ignore_index=True,
    )
    files = {
        k: table(OUT / (k + ".csv"), v) for k, v in [("annual", t), ("mean", result)]
    }
    source = [OUT / k for k in ("orthogonal.py", "test_orthogonal.py", "reversal.py")]
    source += [
        W / "western/years.csv",
        Y / "evidence/decomposition.csv",
        Y / "binding.json",
        F / "seal.json",
        F / "evidence/bands.csv",
    ]
    meta = dict(
        inputs={p.relative_to(BASE).as_posix(): digest(p) for p in source},
        summaries=files,
        timing="Post hoc, including the 2026 reversal in Japan.",
        recomputed_rows=int((t.sites > 0).sum()),
        unavailable=int((t.sites == 0).sum()),
    )
    write(OUT / "record.json", meta)
    cols = [
        "study",
        "region",
        "model",
        "endpoint",
        "early_self",
        "early_cross",
        "gain",
        "gain_offset",
        "gain_between",
        "gain_within",
    ]
    print(
        t[(t.study == "partial") & (t.model == "short_S") & (t.support == "standard")][
            cols
        ]
        .round(5)
        .to_string(index=False)
    )
    print(
        result[result.support == "standard"][["panel", *cols[2:]]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
