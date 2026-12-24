"""Reconstruct and verify the matched paths at the same within-year starts."""

import argparse
import json
import numpy as np
import pandas as pd
from networks import (
    COHORTS,
    AREAS,
    YEARS,
    ALL,
    RESULT,
    WORK,
    sha,
    dump,
    locked,
    frame,
    paths,
    checksum,
    integrity,
    save_table,
    X,
    C,
    J,
)
from joint import assess, report, summarize_windows, CORE, DAILY, TERMS, REPS
from pacific_lock import released
from release_calendar import require_release
from embargo import require_release as previous
from transfer_scores import TestPanel
from score_calendar import Evaluation as Geographic
from pacific_score import Evaluation as Pacific


def build(g, reg, year):
    c = frame(g, reg, year)
    if g == "transfer":
        return TestPanel(c)
    if g == "calendar":
        return Geographic(c)
    return Pacific(c, "main")


def verify_prior_windows(g, reg, year, t):
    p = {"transfer": X, "calendar": C, "pacific": J}[g]
    if g == "pacific":
        # The Pacific scores on public annual rows use full-calendar issue dates.
        from pacific_score import WORK as results

        d = pd.read_csv(results / "windows.csv")
        d = d[d["mode"] == "within_year"]
    else:
        d = pd.read_csv(p / "evidence" / "annual.csv")
    name = reg + "_target" if g == "transfer" else reg
    frame = d[(d.panel == name) & (d.year == year)].copy()
    if g != "pacific":
        frame.loc[frame.model == "project_early", "model"] = "short"
    keys = ["model", "endpoint"]
    a = t.merge(frame, on=keys, suffixes=("_new", "_parent"), validate="one_to_one")
    for k in ("sites", "records"):
        assert np.array_equal(a[k + "_new"], a[k + "_parent"])
    assert len(a) >= 28
    delta = float(np.max(np.abs(a.rmse_new - a.rmse_parent)))
    assert delta < 1e-8
    return len(a), delta


def run_case(rows, key, reg, year, device, binding):
    item = rows.loc[(key, reg, year)]
    folder = WORK / (key + "_" + reg)
    folder.mkdir(parents=True, exist_ok=True)
    end = folder / (str(year) + ".json")
    f = end.with_suffix(".npz")
    if end.exists():
        r = json.loads(end.read_bytes())
        assert (
            r["binding"] == binding and r["device"] == device and sha(f) == r["digest"]
        )
        with np.load(f) as u:
            a, b = u["point"], u["draws"]
        result = []
        for v in ("window", "daily", "identity"):
            loc = folder / (str(year) + "_" + v + ".csv")
            assert sha(loc) == r[v]
            result.append(pd.read_csv(loc, float_precision="round_trip"))
        return (a, b, *result, r)
    p = build(key, reg, year)
    pred = paths(p.case, key)
    assert p.n == item.starts and p.m == item.sites
    assert sha(p.case.path / "info.npz") == item["info"]
    for k in ALL:
        assert checksum(pred[k]) == item[k]
    a, b, t, d, s = assess(p, pred, device)
    np.savez(f, point=a, draws=b)
    count, diff = verify_prior_windows(key, reg, year, t)
    r = dict(
        study=key,
        region=reg,
        year=year,
        binding=binding,
        device=device,
        replicates=len(b),
        digest=sha(f),
        rechecked=count,
        max_mm=diff,
    )
    for v, name in [(t, "window"), (d, "daily"), (s, "identity")]:
        v["study"] = key
        v["region"] = reg
        v["year"] = year
        loc = folder / (str(year) + "_" + name + ".csv")
        v.to_csv(loc, index=False, lineterminator="\n")
        r[name] = sha(loc)
    dump(r, end)
    return a, b, t, d, s, r


def summarize(d):
    core = d[d["mode"] == "combined"]
    for name in ("pacific", "windows", "products"):
        f = core[core.family == name]
        print(
            f[
                [
                    "baseline",
                    "model",
                    "endpoint",
                    "gain",
                    "sim_low",
                    "sim_high",
                    "positive",
                ]
            ]
            .round(5)
            .to_string(index=False)
        )
    return core


def checks(out, means):
    for family, pop in [("windows", "regions"), ("pacific", "pacific")]:
        values = out.query("family==@family")
        tab = means[means.population == pop].pivot(
            index="endpoint", columns="model", values="rmse"
        )
        for row in values.itertuples():
            val = tab.at[row.endpoint, row.baseline] - tab.at[row.endpoint, row.model]
            assert abs(row.gain - val) < 1e-9
    terms = out[out.family == "products"].groupby(["model", "endpoint"]).gain.sum()
    for (k, e), v in terms.items():
        q = means[(means.population == "regions") & (means.endpoint == e)].set_index(
            "model"
        )
        assert abs(q.at["season", "rmse"] - q.at[k, "rmse"] - v) < 1e-8


def run(device):
    assert __debug__
    releases = dict(transfer=previous(), calendar=require_release(), pacific=released())
    binding = locked()
    inventory = integrity().set_index(["study", "region", "year"])
    window, daily, products, cache = [], [], [], []
    scores = np.empty((len(COHORTS), len(YEARS), len(CORE + DAILY + TERMS)), float)
    sim = np.empty((len(COHORTS), len(YEARS), REPS, scores.shape[-1]), float)
    for i, (g, reg) in enumerate(COHORTS):
        for j, year in enumerate(YEARS):
            a, b, t, d, s, r = run_case(inventory, g, reg, year, device, binding)
            window.append(t)
            daily.append(d)
            products.append(s)
            cache.append(r)
            scores[i, j] = a
            sim[i, j] = b
        print(g, reg, "complete", flush=True)
    v = pd.concat(window, ignore_index=True)
    leads = pd.concat(daily, ignore_index=True)
    parts = pd.concat(products, ignore_index=True)
    assert np.isfinite(sim).all()
    means = summarize_windows(v)
    report_df, horizon, deletion, conclusion = report(scores, sim)
    core = summarize(report_df)
    checks(core, means)
    by = v.groupby(["study", "region", "model", "endpoint"])
    panel = (
        by[["rmse", "mae", "mse", "bias"]]
        .mean()
        .assign(
            years=by.year.nunique(), site_years=by.sites.sum(), records=by.records.sum()
        )
        .reset_index()
    )
    assert panel.years.eq(9).all()
    sites = means[means.population == "sites"].pivot(
        index="endpoint", columns="model", values="rmse"
    )
    sensitivity = pd.DataFrame(CORE, columns=["baseline", "model", "endpoint"])
    sensitivity["gain"] = [sites.at[e, k] - sites.at[e, m] for k, m, e in CORE]
    sensitivity = sensitivity.assign(population="sites", inclusion="all")
    deletion = pd.concat([deletion, sensitivity], ignore_index=True)
    files = {}
    for d, name in (
        (pd.DataFrame(cache), "draws"),
        (means, "windows"),
        (horizon, "horizons"),
        (panel, "panels"),
        (summarize_windows(leads), "daily"),
        (report_df, "intervals"),
        (deletion, "sensitivity"),
        (parts, "decomposition"),
        (v, "annual"),
    ):
        files[name] = sha(save_table(d, name, RESULT))
    assert locked() == binding
    dump(
        dict(
            binding=binding,
            files=files,
            releases=releases,
            check=conclusion,
            repeated=sum(c["rechecked"] for c in cache),
            max_difference=max(c["max_mm"] for c in cache),
            regions=list(AREAS),
            years=list(YEARS),
            device=device,
        ),
        RESULT / "receipt.json",
    )
    print(horizon[horizon["mode"] == "combined"].to_string(index=False), flush=True)
    print(conclusion, flush=True)


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(pa.parse_args().device)
