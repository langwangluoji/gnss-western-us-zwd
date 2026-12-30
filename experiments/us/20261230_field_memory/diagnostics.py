"""Paired, template-level exploratory analyses. Run with --write only to publish tables."""
import argparse
import json

import numpy as np
import pandas as pd

from memory_fields import HERE, PRIOR, file_sha
from resolution import network_summary, precision_summary
from rate_probe import performance, summary

PILOT = HERE/"pilot"
B = 4096


def read(name):
    return pd.read_csv(PILOT/(name+".csv"), keep_default_na=False, na_values=["NA"])


def check_table(data, name, tol=2e-6):
    published = read(name)
    pd.testing.assert_frame_equal(data.reset_index(drop=True), published,
                                  check_dtype=False, rtol=1e-8, atol=tol)


def verify():
    for path in ("run.json", "rate_run.json"):
        run = json.loads((PILOT/path).read_text(encoding="utf8"))
        for src, expected in run["source"].items():
            file = (PRIOR if src == "world.py" else HERE)/src
            assert file_sha(file) == expected, src
    frame = read("readout_units")
    assert len(frame) == 48*4*7
    assert not frame.duplicated(["law", "model", "template", "policy"]).any()
    for row in read("readout_effects").itertuples():
        tab = frame[(frame.law == row.law) & (frame.model == row.model)]
        d = tab.set_index(["template", "policy"]).unstack()
        k = row.contrast[2:]
        u, v = d.no_B, d.with_B
        delta0, delta1 = (u.P-u[k]).mean(), (v.P-v[k]).mean()
        np.testing.assert_allclose([v.P.mean(), v[k].mean(), delta0, delta1, delta0-delta1],
                                   [row.P_mse, row.control_mse, row.delta_no_B, row.delta_B, row.D],
                                   atol=3e-7)
    grid = read("conditional")
    assert len(grid) == 480 and not grid.duplicated(["template", "gap", "law"]).any()
    np.testing.assert_allclose(grid.R10-grid.R11-grid.R00+grid.R01, grid.J, atol=3e-7)
    assert (grid.J < 0).all()
    check_table(precision_summary(read("precision_units")), "precision_summary")
    check_table(network_summary(read("network_units")), "network_summary")
    check_table(summary(read("rate_units")), "rate_summary")


def intervals(effects, seed, n):
    # Joint nonparametric bootstrap of complete template records. Recompute
    # ratios in each draw. A constant contrast has no observable variability.
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.ones(n)/n, B)/n
    w = np.vstack([np.full((1, n), 1/n), w])
    estimates = []
    for x, y in effects.values():
        assert len(x) == n and np.all(np.isfinite(x))
        estimates.append((w @ x) if y is None else (w @ x)/(w @ y))
    arr = np.stack(estimates, axis=1)
    center, draws = arr[0], arr[1:]
    sd = draws.std(axis=0, ddof=1)
    ok = sd > 1e-10
    crit = np.quantile(np.max(np.abs((draws[:, ok]-center[ok])/sd[ok]), axis=1), .95)
    rows = []
    for i, (model, comp, metric) in enumerate(effects):
        half = crit*sd[i] if ok[i] else np.nan
        rows.append([model, comp, metric, n, center[i], sd[i], center[i]-half, center[i]+half,
                     "estimable" if ok[i] else "constant", crit])
    return pd.DataFrame(rows, columns="arch contrast metric n point se low high status critical".split())


def reader_intervals():
    frame = read("readout_units")
    cols = {}
    for arch in ("graph", "transformer"):
        for k in ("E", "R"):
            effects = {}
            for law in ("M", "G"):
                tab = frame[(frame.model == arch) & (frame.law == law)]
                z = tab.set_index(["template", "policy"]).unstack()
                dx = z.no_B.P-z.no_B[k]
                dy = z.with_B.P-z.with_B[k]
                effects[law] = dx-dy
                if law == "M":
                    cols[arch, "P-"+k, "D"] = (dx-dy, None)
                    cols[arch, "P-"+k, "delta_B"] = (dy, None)
                    cols[arch, "P-"+k, "delta_no_B_pct"] = (100*dx, z.no_B[k])
            cols[arch, "P-"+k, "D_M_minus_G"] = (effects["M"]-effects["G"], None)
    return intervals(cols, 21054, 48)


def regret(raw):
    # Equal weight across the announced rates. Geometry is unrestricted,
    # but the site must be chosen before knowing the encoding rate.
    tab = []
    for law, group in raw.groupby("law"):
        keys = ["template", "bits"]
        c = group.pivot(index=keys, columns="side", values="with_B")
        diff = (c.near-c.far).unstack()
        for name, d in (("ends", diff[["1", "full"]]), ("all", diff)):
            fixed_near = d.clip(lower=0).mean(axis=1)
            fixed_far = -d.clip(upper=0).mean(axis=1)
            gap = np.minimum(fixed_near, fixed_far)
            np.testing.assert_allclose(gap, .5*(d.abs().mean(1)-d.mean(1).abs()))
            tab.append([law, name, len(gap), int((gap > 1e-8).sum()), gap.mean(),
                        gap.min(), gap.max(), fixed_near.mean(), fixed_far.mean()])
    return pd.DataFrame(tab, columns=("law rates templates positive blind_floor mean_min "
                                      "mean_max near_cost far_cost").split())


def rate_intervals():
    df = performance(read("rate_units"))
    cols = {}
    for (law, arch), sub in df.groupby(["law", "arch"]):
        for name, group in (("ends", sub[sub.rate.isin(["1", "full"])]), ("all", sub)):
            a = group.groupby("template").mean(numeric_only=True)
            cols[arch, law+"_"+name, "delta_B"] = (a.delta_yes, None)
            cols[arch, law+"_"+name, "delta_no_B_pct"] = (100*a.delta_no, a.no_blind)
            cols[arch, law+"_"+name, "D"] = (a.delta_no-a.delta_yes, None)
            for target in ("near", "far"):
                cols[arch, law+"_"+name, "delta_B_vs_"+target] = (
                    a.yes_informed-a["yes_"+target], None)
    return intervals(cols, 23065, 96)


def power(reader):
    # Sensitivity only: use the isolated M E contrasts to model hypothetical
    # changes, not the (identically zero) M R comparisons. Preserve template,
    # M/G and backbone dependencies within each bootstrap trial.
    frame = read("readout_units")
    n = 48
    r = np.random.default_rng(58762)
    w = r.multinomial(n, np.ones(n)/n, B)/n - 1/n
    output = []
    for pct in (1, 2, 3):
        any_arch = []
        for arch in ("graph", "transformer"):
            z = frame[frame.model == arch].set_index(["template", "law", "policy"]).unstack([1, 2])
            baseline = z.with_B["M", "E"].mean()
            zero = z.no_B["M", "E"].mean()
            x = z.no_B["M", "P"]-z.no_B["M", "E"]
            y = z.with_B["M", "P"]-z.with_B["M", "E"]
            g = z.gain["G", "P"]-z.gain["G", "E"]
            gain = baseline*pct/100
            bounds = reader[(reader.arch == arch) & (reader.contrast == "P-E")].set_index("metric")
            margins = bounds.high - bounds.point
            hit = w @ y - gain + margins.delta_B < 0
            no_worse = 100*(w @ x)/zero + margins.delta_no_B_pct <= 1
            joint = hit & no_worse & (w @ (x-y) + gain > margins.D)
            shared = joint & (w @ (x-y-g) + gain > margins.D_M_minus_G)
            mde = margins.D - np.quantile(w @ (x-y), .2)
            output.append([pct, arch, hit.mean(), joint.mean(), shared.mean(), mde])
            any_arch.append([hit, joint, shared])
        combined = np.logical_and(*any_arch).mean(1)
        output.append([pct, "both", *combined, np.nan])
    return pd.DataFrame(output, columns="pct arch B_only three_conditions plus_MG D_80".split())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    verify()
    reader = reader_intervals()
    for name, data in (("reader_intervals", reader), ("rate_intervals", rate_intervals()),
                       ("fixed_regret", regret(read("precision_units"))), ("sensitivity", power(reader))):
        print(name, data.round(5).to_string(index=False), sep="\n")
        if args.write:
            data.to_csv(PILOT/(name+".csv"), index=False, float_format="%.12g", na_rep="NA")
        else:
            check_table(data, name)
