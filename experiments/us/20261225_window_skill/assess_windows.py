"""Reconstruct precomputed RMSEs and split the contributions in millimetres."""

import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
H = HERE.parent / "20261224_horizon90"
X = HERE.parent / "20261225_transfer90"
C = HERE.parent / "20261225_calendar90"
J = HERE.parent / "20261225_pacific90"
sys.path[:0] = list(map(str, [H, X, C, J]))
from rooted import (
    PARTS,
    ENDPOINTS,
    center,
    same_dates,
    components,
    identity,
    replicates,
)
from daily import OUT, sha, dump
from verification import Panel, save_table, ENDPOINTS as BANDS
from spec import Case, YEARS
from resampling import REPS, SEED, draw_blocks, year_samples
from intervals import intervals

EARLY = [("season", "split"), ("season", "gru")]
ARCHIVE = OUT / "window_skill"
CHOICES = ("western", "transfer", "calendar", "pacific")
SOURCE = dict(zip(CHOICES, [H, X, C, J]))


def inputs(group):
    source = SOURCE[group]
    if group == "western":
        from freeze import require_seal

        require_seal()
        p = OUT / "verification/windows_all.csv"
        d = pd.read_csv(p).query(
            "period=='main' and mode=='standard' and sample=='pair' and year<2026"
        )
        d = d[d.region.isin(("original", "additional", "balloon"))].rename(
            columns={"region": "panel"}
        )
        data = [
            (key, [Panel(Case(key, y)) for y in YEARS])
            for key in ("original", "additional", "balloon")
        ]
        pairs = [*EARLY, ("season", "short_only")]
    else:
        p = source / "evidence/annual.csv"
        d = pd.read_csv(p)
        if group == "transfer":
            from transfer_scores import TestPanel as P
            from casework import Frame

            data = [
                (a + "_" + b, [P(Frame(a, b, y)) for y in range(2017, 2026)])
                for a, b in (
                    ("west", "target"),
                    ("east", "target"),
                    ("japan", "target"),
                    ("east", "sonde"),
                )
            ]
            pairs = [*EARLY, ("season", "project_early")]
        elif group == "calendar":
            from score_calendar import Evaluation as P
            from issue_set import Trial, DOMAINS

            data = [(r, [P(Trial(r, y)) for y in range(2017, 2026)]) for r in DOMAINS]
            pairs = [
                ("season", "split"),
                ("calendar", "dynamic"),
                ("season", "dynamic"),
                ("calendar", "early"),
            ]
        else:
            assert group == "pacific"
            from pacific_score import Evaluation as P
            from pacific_issue import Case as Trial, REGIONS

            data = [(r, [P(Trial(r, y)) for y in range(2017, 2026)]) for r in REGIONS]
            pairs = [
                ("season", "split"),
                ("calendar", "extended"),
                ("calendar", "early"),
            ]
    return (
        data,
        pairs,
        d.set_index(["panel", "year", "model", "endpoint"]).sort_index(),
        sha(p),
    )


def support(p, n, mode):
    return p.keep(mode=mode)[..., BANDS.index(f"D1-{n}")]


def series(key, panels, baseline, model, k, n, saved, bootstrap=False):
    rows = []
    pieces = []
    diffs = []
    obs = []
    draws = []

    def add(y, mode, **stats):
        rows.append(
            dict(
                panel=key,
                year=y,
                baseline=baseline,
                model=model,
                cutoff=k,
                length=n,
                support=mode,
                **stats,
            )
        )

    for p in panels:
        assert np.array_equal(panels[0].names, p.names)
        keep = support(p, n, "standard")
        u, v = components(p.yday, p.pred(baseline), p.pred(model), keep, k, n)
        st = identity(u, v)
        assert st is not None
        for name, rmse in [(baseline, "baseline_rmse"), (model, "model_rmse")]:
            prior = saved.loc[(key, p.year, name, f"D1-{n}"), :]
            assert (
                int(prior.sites) == st["sites"] and int(prior.records) == st["starts"]
            )
            diff = abs(st[rmse] - prior.rmse)
            assert diff < 5.1e-8, (key, p.year, name, n, st[rmse], prior.rmse)
            diffs.append(diff)
        add(p.year, "standard", **st)
        complete = support(p, n, "complete")
        assert not (complete & ~keep).any()
        pieces.append((u, complete, same_dates(p.dates, k, n)))
        other = identity(u, complete)
        if other is not None:
            add(p.year, "complete", **other)
        if bootstrap:
            weights = draw_blocks(
                p.n, 90, REPS, np.random.default_rng(SEED + p.year * 1000 + 90)
            )
            d = replicates(u, v, weights)
            point = np.array([st[r] for r in PARTS])
            np.testing.assert_allclose(d[:, :3].sum(1), d[:, 3], atol=3.0e-8)
            obs.append(point)
            draws.append(d)
    for p, split in zip(panels, center(pieces), strict=True):
        for label, (a, m) in zip(("matched", "centered"), split, strict=True):
            stats = identity(a, m)
            if stats is not None:
                add(p.year, label, **stats)
    return rows, diffs, np.array(obs), np.array(draws)


def inference(points, draws, folder):
    point = np.concatenate(points, axis=1)
    joint = np.concatenate(draws, axis=2)
    out = []
    for k, sim in year_samples(point, joint, seed=SEED + 90).items():
        u = pd.DataFrame(
            [(n, part) for n in ENDPOINTS for part in PARTS], columns=["length", "term"]
        )
        u["mode"] = k
        u["replicates"] = len(sim)
        for name, value in intervals(point, sim).items():
            u[name] = value
        out.append(u)
    z = pd.concat(out, ignore_index=True)
    save_table(z, "intervals", folder)
    print(
        z[z["mode"] == "combined"][
            ["length", "term", "gain", "sim_low", "sim_high", "positive"]
        ]
        .round(5)
        .to_string(index=False)
    )


def run(group):
    data, pairs, d, score_sha = inputs(group)
    folder = HERE / group
    values = []
    checks = []
    obs = []
    draws = []
    for key, panels in data:
        for a, b in pairs:
            # The isolated week-only control was issued only for the original 222 sites.
            if b == "short_only" and key != "original":
                continue
            for k in (7, 3):
                for n in ENDPOINTS:
                    boot = key == "original" and k == 7 and b == "split"
                    tables, diffs, p, reps = series(key, panels, a, b, k, n, d, boot)
                    values += tables
                    checks += diffs
                    if boot:
                        obs.append(p)
                        draws.append(reps)
        print(group, key, len(values), "rows", max(checks), flush=True)
    df = pd.DataFrame(values)
    flags = (df.cutoff == 7) & df.model.isin(["short_only", "project_early", "early"])
    assert flags.any() and df[flags].later_added.abs().max() < 1.0e-8
    np.testing.assert_allclose(
        df.total, df.early_self + df.early_cross + df.later_added, atol=2.0e-8
    )
    np.testing.assert_allclose(
        df.total, df.symmetric_first + df.symmetric_later, atol=2.0e-8
    )
    file = save_table(df, "years", folder)
    ids = ["panel", "baseline", "model", "cutoff", "length", "support"]
    g = df.groupby(ids)
    summary = g.mean().drop(columns=["year", "sites", "starts"])
    summary["years"] = g.year.nunique()
    summary["site_years"] = g.sites.sum()
    summary["valid_starts"] = g.starts.sum()
    final = save_table(summary.reset_index(), "summary", folder)
    if obs:
        inference(obs, draws, folder)
    receipt = dict(
        stage=group,
        release=json.loads((SOURCE[group] / "release_receipt.json").read_bytes()),
        scores=score_sha,
        comparisons_with_repetition=len(checks),
        max_abs_rmse_mm=max(checks),
        annual=sha(file),
        summary=sha(final),
        sources={
            k: sha(HERE / k) for k in ("rooted.py", "assess_windows.py", "design.json")
        },
    )
    dump(receipt, folder / "receipt.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", nargs="+", choices=CHOICES)
    for k in p.parse_args().group:
        run(k)
